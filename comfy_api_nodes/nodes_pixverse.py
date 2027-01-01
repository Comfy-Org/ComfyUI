import re
import uuid
from io import BytesIO

import torch
from typing_extensions import override
from comfy_api.latest import IO, ComfyExtension, Input, Types
from comfy_api_nodes.apis.pixverse import (
    PixverseTextVideoRequest,
    PixverseImageVideoRequest,
    PixverseTransitionVideoRequest,
    PixverseImageUploadResponse,
    PixverseMediaUploadResponse,
    PixverseVideoResponse,
    PixverseGenerationStatusResponse,
    PixverseAspectRatio,
    PixverseImageReference,
    PixverseQuality,
    PixverseDuration,
    PixverseMotionMode,
    PixverseReferenceType,
    PixverseStatus,
    PixverseAudioReference,
    PixverseV6AspectRatio,
    PixverseV6ExtendVideoRequest,
    PixverseV6FusionVideoRequest,
    PixverseV6ImageVideoRequest,
    PixverseV6Style,
    PixverseV6TextVideoRequest,
    PixverseV6TransitionVideoRequest,
    PixverseV7FusionVideoRequest,
    PixverseV7ImageVideoRequest,
    PixverseV7Quality,
    PixverseV7TextVideoRequest,
    PixverseVideoReference,
    PixverseIO,
    pixverse_templates,
)
from comfy_api_nodes.util import (
    ApiEndpoint,
    download_url_to_video_output,
    downscale_video_to_max_pixels,
    poll_op,
    sync_op,
    upload_audio_to_comfyapi,
    upload_file_to_comfyapi,
    upload_images_to_comfyapi,
    upload_video_to_comfyapi,
    validate_image_aspect_ratio,
    validate_string,
    validate_video_dimensions,
    validate_video_duration,
)

AVERAGE_DURATION_T2V = 32
AVERAGE_DURATION_I2V = 30
AVERAGE_DURATION_T2T = 52

V6_MAX_PROMPT_LENGTH = 5000
V6_MAX_NEGATIVE_PROMPT_LENGTH = 2048
V6_MIN_DURATION = 1
V6_MAX_DURATION = 15
V6_MAX_SUBJECTS = 8
V6_MAX_BACKGROUNDS = 2
V6_MAX_REFERENCE_IMAGES_OMNI = 10
V6_MAX_REFERENCE_IMAGES_PLAIN = 7
V6_MAX_REFERENCE_VIDEOS = 2
V6_MAX_REFERENCE_VIDEO_SECONDS = 15
V6_EXTEND_SOURCE_SECONDS_LIMIT = 40
V6_MAX_SOURCE_VIDEO_SIDE = 1920

V7_MIN_DURATION = 3
V7_MAX_DURATION = 60
V7_MAX_PROMPT_LENGTH = 20000
V7_MAX_REFERENCE_IMAGES = 30
V7_MAX_REFERENCE_CLIPS = 5
V7_MIN_REFERENCE_CLIP_SECONDS = 3
V7_MAX_REFERENCE_CLIPS_SECONDS = 30
V7_MAX_REFERENCE_VIDEO_SIDE = 3836
V7_MAX_REFERENCE_VIDEO_BYTES = 50 * 1024 * 1024

PIXVERSE_STATUS_LABELS = {
    PixverseStatus.successful: "completed",
    PixverseStatus.generating: "generating",
    PixverseStatus.deleted: "deleted",
    PixverseStatus.contents_moderation: "content moderation failed",
    PixverseStatus.failed: "generation failed",
}
PIXVERSE_COMPLETED_STATUSES = ["completed"]
PIXVERSE_FAILED_STATUSES = ["deleted", "content moderation failed", "generation failed"]


def _pixverse_status(response) -> str:
    resp = getattr(response, "Resp", None)
    status = getattr(resp, "status", None)
    return PIXVERSE_STATUS_LABELS.get(status, f"unknown status {status}")


async def _upload_media_to_pixverse(cls: type[IO.ComfyNode], file_url: str, kind: str) -> int:
    response_upload = await sync_op(
        cls,
        ApiEndpoint(path="/proxy/pixverse/media/upload", method="POST"),
        response_model=PixverseMediaUploadResponse,
        data={"file_url": file_url},
        content_type="multipart/form-data",
    )
    if response_upload.Resp is None or response_upload.Resp.media_id is None:
        raise Exception(f"PixVerse {kind} upload request failed: '{response_upload.ErrMsg}'")
    return response_upload.Resp.media_id


async def upload_video_to_pixverse(cls: type[IO.ComfyNode], video: Input.Video) -> int:
    return await _upload_media_to_pixverse(cls, await upload_video_to_comfyapi(cls, video), "video")


async def upload_audio_to_pixverse(cls: type[IO.ComfyNode], audio: Input.Audio) -> int:
    file_url = await upload_audio_to_comfyapi(
        cls, audio, container_format="mp3", codec_name="libmp3lame", mime_type="audio/mpeg"
    )
    return await _upload_media_to_pixverse(cls, file_url, "audio")


async def upload_image_to_pixverse(cls: type[IO.ComfyNode], image: torch.Tensor) -> int:
    image_urls = await upload_images_to_comfyapi(cls, image, max_images=1)
    response_upload = await sync_op(
        cls,
        ApiEndpoint(path="/proxy/pixverse/image/upload", method="POST"),
        response_model=PixverseImageUploadResponse,
        data={"image_url": image_urls[0]},
        content_type="multipart/form-data",
    )
    if response_upload.Resp is None or response_upload.Resp.img_id is None:
        raise Exception(f"PixVerse image upload request failed: '{response_upload.ErrMsg}'")
    return response_upload.Resp.img_id


class PixverseTemplateNode(IO.ComfyNode):
    """
    Select template for PixVerse Video generation.
    """

    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseTemplateNode",
            display_name="PixVerse Template",
            category="partner/video/PixVerse",
            inputs=[
                IO.Combo.Input("template", options=list(pixverse_templates.keys())),
            ],
            outputs=[IO.Custom(PixverseIO.TEMPLATE).Output(display_name="pixverse_template")],
        )

    @classmethod
    def execute(cls, template: str) -> IO.NodeOutput:
        template_id = pixverse_templates.get(template, None)
        if template_id is None:
            raise Exception(f"Template '{template}' is not recognized.")
        return IO.NodeOutput(template_id)


class PixverseTextToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseTextToVideoNode",
            display_name="PixVerse Text to Video",
            category="partner/video/PixVerse",
            description="Generates videos based on prompt and output_size.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the video generation",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=PixverseAspectRatio,
                ),
                IO.Combo.Input(
                    "quality",
                    options=PixverseQuality,
                    default=PixverseQuality.res_540p,
                ),
                IO.Combo.Input(
                    "duration_seconds",
                    options=PixverseDuration,
                ),
                IO.Combo.Input(
                    "motion_mode",
                    options=PixverseMotionMode,
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed for video generation.",
                ),
                IO.String.Input(
                    "negative_prompt",
                    default="",
                    multiline=True,
                    tooltip="An optional text description of undesired elements on an image.",
                    optional=True,
                ),
                IO.Custom(PixverseIO.TEMPLATE).Input(
                    "pixverse_template",
                    tooltip="An optional template to influence style of generation, created by the PixVerse Template node.",
                    optional=True,
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_VIDEO,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        aspect_ratio: str,
        quality: str,
        duration_seconds: int,
        motion_mode: str,
        seed,
        negative_prompt: str = None,
        pixverse_template: int = None,
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=False, min_length=1)
        # 1080p is limited to 5 seconds duration
        # only normal motion_mode supported for 1080p or for non-5 second duration
        if quality == PixverseQuality.res_1080p:
            motion_mode = PixverseMotionMode.normal
            duration_seconds = PixverseDuration.dur_5
        elif duration_seconds != PixverseDuration.dur_5:
            motion_mode = PixverseMotionMode.normal

        response_api = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/pixverse/video/text/generate", method="POST"),
            response_model=PixverseVideoResponse,
            data=PixverseTextVideoRequest(
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                quality=quality,
                duration=duration_seconds,
                motion_mode=motion_mode,
                negative_prompt=negative_prompt if negative_prompt else None,
                template_id=pixverse_template,
                seed=seed,
            ),
        )
        if response_api.Resp is None:
            raise Exception(f"PixVerse request failed: '{response_api.ErrMsg}'")

        response_poll = await poll_op(
            cls,
            ApiEndpoint(path=f"/proxy/pixverse/video/result/{response_api.Resp.video_id}"),
            response_model=PixverseGenerationStatusResponse,
            completed_statuses=PIXVERSE_COMPLETED_STATUSES,
            failed_statuses=PIXVERSE_FAILED_STATUSES,
            status_extractor=_pixverse_status,
            estimated_duration=AVERAGE_DURATION_T2V,
        )
        return IO.NodeOutput(await download_url_to_video_output(response_poll.Resp.url))


class PixverseImageToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseImageToVideoNode",
            display_name="PixVerse Image to Video",
            category="partner/video/PixVerse",
            description="Generates videos based on prompt and output_size.",
            inputs=[
                IO.Image.Input("image"),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the video generation",
                ),
                IO.Combo.Input(
                    "quality",
                    options=PixverseQuality,
                    default=PixverseQuality.res_540p,
                ),
                IO.Combo.Input(
                    "duration_seconds",
                    options=PixverseDuration,
                ),
                IO.Combo.Input(
                    "motion_mode",
                    options=PixverseMotionMode,
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed for video generation.",
                ),
                IO.String.Input(
                    "negative_prompt",
                    default="",
                    multiline=True,
                    tooltip="An optional text description of undesired elements on an image.",
                    optional=True,
                ),
                IO.Custom(PixverseIO.TEMPLATE).Input(
                    "pixverse_template",
                    tooltip="An optional template to influence style of generation, created by the PixVerse Template node.",
                    optional=True,
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_VIDEO,
        )

    @classmethod
    async def execute(
        cls,
        image: torch.Tensor,
        prompt: str,
        quality: str,
        duration_seconds: int,
        motion_mode: str,
        seed,
        negative_prompt: str = None,
        pixverse_template: int = None,
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=False)
        img_id = await upload_image_to_pixverse(cls, image)

        # 1080p is limited to 5 seconds duration
        # only normal motion_mode supported for 1080p or for non-5 second duration
        if quality == PixverseQuality.res_1080p:
            motion_mode = PixverseMotionMode.normal
            duration_seconds = PixverseDuration.dur_5
        elif duration_seconds != PixverseDuration.dur_5:
            motion_mode = PixverseMotionMode.normal

        response_api = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/pixverse/video/img/generate", method="POST"),
            response_model=PixverseVideoResponse,
            data=PixverseImageVideoRequest(
                img_id=img_id,
                prompt=prompt,
                quality=quality,
                duration=duration_seconds,
                motion_mode=motion_mode,
                negative_prompt=negative_prompt if negative_prompt else None,
                template_id=pixverse_template,
                seed=seed,
            ),
        )

        if response_api.Resp is None:
            raise Exception(f"PixVerse request failed: '{response_api.ErrMsg}'")

        response_poll = await poll_op(
            cls,
            ApiEndpoint(path=f"/proxy/pixverse/video/result/{response_api.Resp.video_id}"),
            response_model=PixverseGenerationStatusResponse,
            completed_statuses=PIXVERSE_COMPLETED_STATUSES,
            failed_statuses=PIXVERSE_FAILED_STATUSES,
            status_extractor=_pixverse_status,
            estimated_duration=AVERAGE_DURATION_I2V,
        )
        return IO.NodeOutput(await download_url_to_video_output(response_poll.Resp.url))


class PixverseTransitionVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseTransitionVideoNode",
            display_name="PixVerse Transition Video",
            category="partner/video/PixVerse",
            description="Generates videos based on prompt and output_size.",
            inputs=[
                IO.Image.Input("first_frame"),
                IO.Image.Input("last_frame"),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Prompt for the video generation",
                ),
                IO.Combo.Input(
                    "quality",
                    options=PixverseQuality,
                    default=PixverseQuality.res_540p,
                ),
                IO.Combo.Input(
                    "duration_seconds",
                    options=PixverseDuration,
                ),
                IO.Combo.Input(
                    "motion_mode",
                    options=PixverseMotionMode,
                ),
                IO.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed for video generation.",
                ),
                IO.String.Input(
                    "negative_prompt",
                    default="",
                    multiline=True,
                    tooltip="An optional text description of undesired elements on an image.",
                    optional=True,
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_VIDEO,
        )

    @classmethod
    async def execute(
        cls,
        first_frame: torch.Tensor,
        last_frame: torch.Tensor,
        prompt: str,
        quality: str,
        duration_seconds: int,
        motion_mode: str,
        seed,
        negative_prompt: str = None,
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=False)
        first_frame_id = await upload_image_to_pixverse(cls, first_frame)
        last_frame_id = await upload_image_to_pixverse(cls, last_frame)

        # 1080p is limited to 5 seconds duration
        # only normal motion_mode supported for 1080p or for non-5 second duration
        if quality == PixverseQuality.res_1080p:
            motion_mode = PixverseMotionMode.normal
            duration_seconds = PixverseDuration.dur_5
        elif duration_seconds != PixverseDuration.dur_5:
            motion_mode = PixverseMotionMode.normal

        response_api = await sync_op(
            cls,
            ApiEndpoint(path="/proxy/pixverse/video/transition/generate", method="POST"),
            response_model=PixverseVideoResponse,
            data=PixverseTransitionVideoRequest(
                first_frame_img=first_frame_id,
                last_frame_img=last_frame_id,
                prompt=prompt,
                quality=quality,
                duration=duration_seconds,
                motion_mode=motion_mode,
                negative_prompt=negative_prompt if negative_prompt else None,
                seed=seed,
            ),
        )

        if response_api.Resp is None:
            raise Exception(f"PixVerse request failed: '{response_api.ErrMsg}'")

        response_poll = await poll_op(
            cls,
            ApiEndpoint(path=f"/proxy/pixverse/video/result/{response_api.Resp.video_id}"),
            response_model=PixverseGenerationStatusResponse,
            completed_statuses=PIXVERSE_COMPLETED_STATUSES,
            failed_statuses=PIXVERSE_FAILED_STATUSES,
            status_extractor=_pixverse_status,
            estimated_duration=AVERAGE_DURATION_T2V,
        )
        return IO.NodeOutput(await download_url_to_video_output(response_poll.Resp.url))


PRICE_BADGE_VIDEO = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["duration_seconds", "quality", "motion_mode"]),
    expr="""
    (
      $prices := {
        "5": {
          "1080p": {"normal": 1.716},
          "720p": {"normal": 0.858, "fast": 1.716},
          "540p": {"normal": 0.6435, "fast": 1.287},
          "360p": {"normal": 0.6435, "fast": 1.287}
        },
        "8": {
          "720p": {"normal": 1.716},
          "540p": {"normal": 1.287},
          "360p": {"normal": 1.287}
        }
      };
      $quality := $lowercase($string($lookup(widgets, "quality")));
      $duration := $quality = "1080p" ? "5" : $string($lookup(widgets, "duration_seconds"));
      $motion := $quality = "1080p" or $duration != "5"
        ? "normal" : $lowercase($string($lookup(widgets, "motion_mode")));
      $price := $lookup($lookup($lookup($prices, $duration), $quality), $motion);
      $type($price) = "number" ? {"type":"usd","usd": $price} : undefined
    )
    """,
)


PIXVERSE_MODELS = {
    "PixVerse V6": "v6",
    "PixVerse V6 Max": "v6-max",
    "PixVerse V7": "v7",
}

PRICE_BADGE_PIXVERSE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(
        widgets=["model", "model.quality", "model.duration_seconds", "model.generate_audio"]
    ),
    expr="""
    (
      $prices := {
        "pixverse v6": {
          "360p": {"false": 0.02431, "true": 0.034034},
          "540p": {"false": 0.034034, "true": 0.043758},
          "720p": {"false": 0.043758, "true": 0.058344},
          "1080p": {"false": 0.087516, "true": 0.111826}
        },
        "pixverse v6 max": $now() < "2026-11-03T00:00:00.000Z"
          ? {
            "360p": {"false": 0.0317778, "true": 0.0444889},
            "540p": {"false": 0.0444889, "true": 0.0572},
            "720p": {"false": 0.0572, "true": 0.0762667},
            "1080p": {"false": 0.1144, "true": 0.1461778}
          }
          : {
            "360p": {"false": 0.0381333, "true": 0.0572},
            "540p": {"false": 0.0572, "true": 0.0699111},
            "720p": {"false": 0.0699111, "true": 0.0953333},
            "1080p": {"false": 0.1398222, "true": 0.1779556}
          }
      };
      $model := $lookup(widgets, "model");
      $table := $type($model) = "string" ? $lookup($prices, $lowercase($model)) : undefined;
      $quality := $lookup(widgets, "model.quality");
      $row := $type($table) = "object" and $type($quality) = "string"
        ? $lookup($table, $lowercase($quality)) : undefined;
      $audio := $string($lookup(widgets, "model.generate_audio")) = "true" ? "true" : "false";
      $pps := $type($row) = "object" ? $lookup($row, $audio) : undefined;
      $durationRaw := $lookup(widgets, "model.duration_seconds");
      $duration := $type($durationRaw) in ["string", "number"] ? $number($durationRaw) : undefined;
      $type($pps) = "number" and $type($duration) = "number"
        ? {"type":"usd","usd": $pps * $duration}
        : undefined
    )
    """,
)


PRICE_BADGE_PIXVERSE_FUSION = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(
        widgets=["model", "model.quality", "model.duration_seconds", "model.generate_audio"],
        input_groups=["videos"],
    ),
    expr="""
    (
      $rates := {
        "pixverse v6": {
          "360p": {"false": 0.02431, "true": 0.034034},
          "540p": {"false": 0.034034, "true": 0.043758},
          "720p": {"false": 0.043758, "true": 0.058344},
          "1080p": {"false": 0.087516, "true": 0.111826}
        }
      };
      $model := $lookup(widgets, "model");
      $table := $type($model) = "string" ? $lookup($rates, $lowercase($model)) : undefined;
      $quality := $lookup(widgets, "model.quality");
      $row := $type($table) = "object" and $type($quality) = "string"
        ? $lookup($table, $lowercase($quality)) : undefined;
      $audio := $string($lookup(widgets, "model.generate_audio")) = "true" ? "true" : "false";
      $pps := $type($row) = "object" ? $lookup($row, $audio) : undefined;
      $hasVideo := $exists(inputGroups) and $lookup(inputGroups, "videos") > 0;
      $durationRaw := $lookup(widgets, "model.duration_seconds");
      $duration := $type($durationRaw) in ["string", "number"] ? $number($durationRaw) : undefined;
      $type($pps) = "number"
        ? ($hasVideo
            ? {"type":"usd","usd": $pps * 2, "format":{"suffix":"/second of reference video"}}
            : ($type($duration) = "number" ? {"type":"usd","usd": $pps * $duration} : undefined))
        : undefined
    )
    """,
)

def _pixverse6_inputs(
    *,
    aspect_ratio_options: list | None = None,
    with_multi_clip: bool = False,
    with_style: bool = True,
    prompt_tooltip: str = "Prompt for the video generation.",
    quality_tooltip: str = "Output resolution. The exact frame size depends on the aspect ratio, "
    "e.g. 720p is 1280x720 at 16:9 and 960x960 at 1:1.",
) -> list:
    inputs = [
        IO.String.Input("prompt", multiline=True, default="", tooltip=prompt_tooltip),
    ]
    if aspect_ratio_options is not None:
        inputs.append(
            IO.Combo.Input(
                "aspect_ratio",
                options=aspect_ratio_options,
                tooltip="Output aspect ratio.",
            )
        )
    inputs += [
        IO.Combo.Input(
            "quality",
            options=PixverseQuality,
            default=PixverseQuality.res_720p,
            tooltip=quality_tooltip,
        ),
        IO.Int.Input(
            "duration_seconds",
            default=5,
            min=V6_MIN_DURATION,
            max=V6_MAX_DURATION,
            tooltip="Length of the generated video in seconds.",
        ),
        IO.Boolean.Input(
            "generate_audio",
            default=True,
            tooltip="Generate a native audio track together with the video.",
        ),
    ]
    if with_multi_clip:
        inputs.append(
            IO.Boolean.Input(
                "multi_clip",
                default=False,
                tooltip="Let the model cut the video into several shots instead of one continuous take.",
            )
        )
    inputs += [
        IO.Int.Input(
            "seed",
            default=42,
            min=0,
            max=2147483647,
            control_after_generate=True,
            tooltip="Seed for video generation. PixVerse records it but does not reproduce a run from it.",
        ),
        IO.String.Input(
            "negative_prompt",
            default="",
            multiline=True,
            optional=True,
            tooltip="An optional text description of undesired elements in the video.",
        ),
    ]
    if with_style:
        inputs.append(
            IO.Combo.Input(
                "style",
                options=PixverseV6Style,
                default=PixverseV6Style.none,
                optional=True,
                tooltip="An optional visual style applied to the whole video.",
            )
        )
    return inputs


def _pixverse_model_input(**kwargs) -> IO.DynamicCombo.Input:
    return IO.DynamicCombo.Input(
        "model",
        options=[IO.DynamicCombo.Option("PixVerse V6", _pixverse6_inputs(**kwargs))],
        tooltip="Model and generation settings.",
    )


def _validate_prompts(prompt: str, negative_prompt: str | None) -> None:
    validate_string(prompt, strip_whitespace=True, min_length=1, max_length=V6_MAX_PROMPT_LENGTH)
    if negative_prompt and len(negative_prompt) > V6_MAX_NEGATIVE_PROMPT_LENGTH:
        raise ValueError(
            f"Negative prompt must be at most {V6_MAX_NEGATIVE_PROMPT_LENGTH} characters, "
            f"got {len(negative_prompt)}."
        )


def _model_style(model: dict) -> str | None:
    style = model.get("style")
    if not style or style == PixverseV6Style.none:
        return None
    return style


def _model_common(model: dict) -> dict:
    _validate_prompts(model["prompt"], model.get("negative_prompt"))
    return {
        "model": PIXVERSE_MODELS[model["model"]],
        "prompt": model["prompt"],
        "quality": model["quality"],
        "duration": model["duration_seconds"],
        "generate_audio_switch": model["generate_audio"],
        "negative_prompt": model.get("negative_prompt") or None,
        "style": _model_style(model),
        "seed": model["seed"],
    }


def _pixverse_error(response) -> Exception:
    code = response.ErrCode
    message = response.ErrMsg or "unknown error"
    if code == 500044:
        return Exception(
            "PixVerse is already running the maximum number of simultaneous generations. "
            "Try again in a moment."
        )
    if code == 500090:
        return Exception("PixVerse rejected the request: the provider account is out of credits.")
    if code == 500063:
        return Exception(f"PixVerse content moderation rejected the request: {message}")
    return Exception(f"PixVerse request failed ({code}): '{message}'")


async def _pixverse_generate(cls: type[IO.ComfyNode], path: str, request) -> IO.NodeOutput:
    response_api = await sync_op(
        cls,
        ApiEndpoint(path=path, method="POST"),
        response_model=PixverseVideoResponse,
        data=request,
    )
    if response_api.Resp is None:
        raise _pixverse_error(response_api)
    response_poll = await poll_op(
        cls,
        ApiEndpoint(path=f"/proxy/pixverse/video/result/{response_api.Resp.video_id}"),
        response_model=PixverseGenerationStatusResponse,
        completed_statuses=PIXVERSE_COMPLETED_STATUSES,
        failed_statuses=PIXVERSE_FAILED_STATUSES,
        status_extractor=_pixverse_status,
    )
    return IO.NodeOutput(await download_url_to_video_output(response_poll.Resp.url))


class PixverseV6TextToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV6TextToVideoNode",
            display_name="PixVerse V6 Text to Video",
            category="partner/video/PixVerse",
            description="Generates a video from a text prompt with PixVerse, optionally with native audio.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "PixVerse V6",
                            _pixverse6_inputs(aspect_ratio_options=PixverseV6AspectRatio, with_multi_clip=True),
                        ),
                        IO.DynamicCombo.Option(
                            "PixVerse V6 Max",
                            _pixverse6_inputs(
                                aspect_ratio_options=PixverseV6AspectRatio,
                                with_multi_clip=True,
                                with_style=False,
                            ),
                        ),
                    ],
                    tooltip="Model and generation settings.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE,
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/text/generate",
            PixverseV6TextVideoRequest(
                **_model_common(model),
                aspect_ratio=model["aspect_ratio"],
                generate_multi_clip_switch=model["multi_clip"],
            ),
        )


class PixverseV6ImageToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV6ImageToVideoNode",
            display_name="PixVerse V6 Image to Video",
            category="partner/video/PixVerse",
            description="Animates an image with PixVerse, optionally with native audio. "
            "The output keeps the aspect ratio of the input image.",
            inputs=[
                IO.Image.Input("image"),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option("PixVerse V6", _pixverse6_inputs(with_multi_clip=True)),
                        IO.DynamicCombo.Option("PixVerse V6 Max", _pixverse6_inputs(with_style=False)),
                    ],
                    tooltip="Model and generation settings.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE,
        )

    @classmethod
    async def execute(cls, image: torch.Tensor, model: dict) -> IO.NodeOutput:
        common = _model_common(model)
        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/img/generate",
            PixverseV6ImageVideoRequest(
                **common,
                img_id=await upload_image_to_pixverse(cls, image),
                generate_multi_clip_switch=model.get("multi_clip"),
            ),
        )


class PixverseV6FirstLastFrameNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV6FirstLastFrameNode",
            display_name="PixVerse V6 First-Last-Frame to Video",
            category="partner/video/PixVerse",
            description="Generates a video that transitions from a first frame to a last frame with PixVerse, "
            "optionally with native audio. The output keeps the aspect ratio of the first frame.",
            inputs=[
                IO.Image.Input("first_frame"),
                IO.Image.Input("last_frame"),
                _pixverse_model_input(prompt_tooltip="Prompt describing the transition."),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE,
        )

    @classmethod
    async def execute(cls, first_frame: torch.Tensor, last_frame: torch.Tensor, model: dict) -> IO.NodeOutput:
        common = _model_common(model)
        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/transition/generate",
            PixverseV6TransitionVideoRequest(
                **common,
                first_frame_img=await upload_image_to_pixverse(cls, first_frame),
                last_frame_img=await upload_image_to_pixverse(cls, last_frame),
            ),
        )


class PixverseV6ExtendVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV6ExtendVideoNode",
            display_name="PixVerse V6 Extend Video",
            category="partner/video/PixVerse",
            description="Continues an existing video with PixVerse, optionally with native audio. The source must "
            "be under 40 seconds and at most 1920px on either side. The output keeps the source's resolution, so "
            "quality sets how well the continuation is rendered rather than the frame size.",
            inputs=[
                IO.Video.Input("video", tooltip="Video to continue."),
                _pixverse_model_input(
                    prompt_tooltip="Prompt describing how the video should continue.",
                    quality_tooltip="Render quality of the generated continuation: 1080p looks markedly better than "
                    "540p or 360p. It never resizes - the output keeps the source video's resolution.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE,
        )

    @classmethod
    async def execute(cls, video: Input.Video, model: dict) -> IO.NodeOutput:
        common = _model_common(model)
        source_seconds = video.get_duration()
        if source_seconds >= V6_EXTEND_SOURCE_SECONDS_LIMIT:
            raise ValueError(
                f"PixVerse extends videos shorter than {V6_EXTEND_SOURCE_SECONDS_LIMIT} seconds; "
                f"this one is {source_seconds:.2f}s."
            )
        validate_video_dimensions(video, max_width=V6_MAX_SOURCE_VIDEO_SIDE, max_height=V6_MAX_SOURCE_VIDEO_SIDE)
        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/extend/generate",
            PixverseV6ExtendVideoRequest(
                **common,
                video_media_id=await upload_video_to_pixverse(cls, video),
            ),
        )


def _rewrite_reference_tags(prompt: str, ref_names: set[str], kinds: str) -> str:
    def repl(match: re.Match) -> str:
        name = match.group(1).lower() + match.group(2)
        if name not in ref_names:
            available = ", ".join(f"@{n}" for n in sorted(ref_names)) or "none"
            raise ValueError(f"@{match.group(1)}{match.group(2)} is not connected. Available references: {available}.")
        return f"@{name} "

    return re.sub(
        rf"(?<![A-Za-z0-9_])@({kinds})([0-9]+)\b\s*",
        repl,
        prompt,
        flags=re.IGNORECASE,
    )


class PixverseV6FusionVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV6FusionVideoNode",
            display_name="PixVerse V6 Fusion (Reference to Video)",
            category="partner/video/PixVerse",
            description="Composes a video from reference subjects, backgrounds and videos with PixVerse. "
            "Place a reference in the scene by naming it in the prompt, for example "
            "'@Subject1 walks through @Background1'. Connecting a reference video switches the model to Omni mode, "
            "where the output length matches the longest reference video.",
            inputs=[
                IO.Autogrow.Input(
                    "subjects",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("subject"),
                        names=[f"subject{i}" for i in range(1, V6_MAX_SUBJECTS + 1)],
                        min=0,
                    ),
                    tooltip="Reference images of the subjects to place in the scene.",
                ),
                IO.Autogrow.Input(
                    "backgrounds",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("background"),
                        names=[f"background{i}" for i in range(1, V6_MAX_BACKGROUNDS + 1)],
                        min=0,
                    ),
                    tooltip="Reference images of the scene the subjects are placed into.",
                ),
                IO.Autogrow.Input(
                    "videos",
                    template=IO.Autogrow.TemplateNames(
                        IO.Video.Input("video"),
                        names=[f"video{i}" for i in range(1, V6_MAX_REFERENCE_VIDEOS + 1)],
                        min=0,
                    ),
                    tooltip="Reference videos to borrow subjects, motion, framing or style from. "
                    "At most two, at most 15 seconds in total.",
                ),
                _pixverse_model_input(
                    aspect_ratio_options=[*[ratio.value for ratio in PixverseV6AspectRatio], "auto"],
                    prompt_tooltip="Prompt for the video generation. Refer to connected references as "
                    "@Subject1, @Background1, @Video1.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE_FUSION,
        )

    @classmethod
    async def execute(
        cls,
        subjects: IO.Autogrow.Type,
        backgrounds: IO.Autogrow.Type,
        videos: IO.Autogrow.Type,
        model: dict,
    ) -> IO.NodeOutput:
        common = _model_common(model)
        aspect_ratio = model["aspect_ratio"]
        subjects = subjects or {}
        backgrounds = backgrounds or {}
        videos = videos or {}
        if not subjects and not backgrounds and not videos:
            raise ValueError("Connect at least one subject, background or reference video.")

        is_omni = bool(videos)
        image_count = len(subjects) + len(backgrounds)
        max_images = V6_MAX_REFERENCE_IMAGES_OMNI if is_omni else V6_MAX_REFERENCE_IMAGES_PLAIN
        if image_count > max_images:
            raise ValueError(
                f"PixVerse accepts at most {max_images} reference images "
                f"{'in Omni mode' if is_omni else 'without a reference video'}, got {image_count}."
            )
        if aspect_ratio == "auto" and not is_omni:
            raise ValueError("aspect_ratio 'auto' requires at least one connected reference video.")

        total_video_seconds = 0.0
        for video in videos.values():
            validate_video_duration(video, max_duration=V6_MAX_REFERENCE_VIDEO_SECONDS)
            total_video_seconds += video.get_duration()
        if total_video_seconds > V6_MAX_REFERENCE_VIDEO_SECONDS:
            raise ValueError(
                f"Reference videos must total at most {V6_MAX_REFERENCE_VIDEO_SECONDS} seconds, "
                f"got {total_video_seconds:.2f}."
            )

        common["prompt"] = _rewrite_reference_tags(
            common["prompt"], set(subjects) | set(backgrounds) | set(videos), "subject|background|video"
        )
        common["duration"] = 0 if is_omni else common["duration"]

        image_references = []
        for ref_name, image in subjects.items():
            image_references.append(
                PixverseImageReference(
                    img_id=await upload_image_to_pixverse(cls, image),
                    ref_name=ref_name,
                    type=PixverseReferenceType.subject,
                )
            )
        for ref_name, image in backgrounds.items():
            image_references.append(
                PixverseImageReference(
                    img_id=await upload_image_to_pixverse(cls, image),
                    ref_name=ref_name,
                    type=PixverseReferenceType.background,
                )
            )
        video_references = []
        for ref_name, video in videos.items():
            video_references.append(
                PixverseVideoReference(
                    ref_name=ref_name,
                    video_media_id=await upload_video_to_pixverse(cls, video),
                )
            )

        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/fusion/generate",
            PixverseV6FusionVideoRequest(
                **common,
                aspect_ratio=aspect_ratio,
                image_references=image_references or None,
                video_references=video_references or None,
                reference_mode="omni" if is_omni else None,
            ),
        )


PRICE_BADGE_PIXVERSE_V7 = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["model.quality", "model.duration_seconds"]),
    expr="""
    (
      $rates := {"480p": 0.0508444, "720p": 0.1016889, "1080p": 0.2033778, "2k": 0.3813333};
      $pps := $lookup($rates, $string($lookup(widgets, "model.quality")));
      $duration := $lookup(widgets, "model.duration_seconds");
      $type($pps) = "number" and $type($duration) = "number"
        ? {"type":"usd","usd": $pps * $duration}
        : undefined
    )
    """,
)


PRICE_BADGE_PIXVERSE_V7_REFERENCE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(
        widgets=["model.quality", "model.duration_seconds"],
        input_groups=["model.videos"],
    ),
    expr="""
    (
      $rates := {"480p": 0.0508444, "720p": 0.1016889, "1080p": 0.2033778, "2k": 0.3813333};
      $pps := $lookup($rates, $string($lookup(widgets, "model.quality")));
      $duration := $lookup(widgets, "model.duration_seconds");
      $videosRaw := $lookup(inputGroups, "model.videos");
      $videos := $videosRaw ? $videosRaw : 0;
      $type($pps) = "number" and $type($duration) = "number"
        ? ($videos > 0
            ? {"type":"range_usd","min_usd": $pps * ($duration + 3 * $videos), "max_usd": $pps * ($duration + 30)}
            : {"type":"usd","usd": $pps * $duration})
        : undefined
    )
    """,
)


def _pixverse7_inputs(*, aspect_ratio_options: list | None, prompt_tooltip: str) -> list:
    inputs = [IO.String.Input("prompt", multiline=True, default="", tooltip=prompt_tooltip)]
    if aspect_ratio_options is not None:
        inputs.append(IO.Combo.Input("aspect_ratio", options=aspect_ratio_options, tooltip="Output aspect ratio."))
    return inputs + [
        IO.Combo.Input(
            "quality",
            options=PixverseV7Quality,
            default=PixverseV7Quality.res_720p,
            tooltip="Output resolution. The exact frame size depends on the aspect ratio, "
            "e.g. 480p is 854x480 at 16:9 and 640x640 at 1:1.",
        ),
        IO.Int.Input(
            "duration_seconds",
            default=5,
            min=V7_MIN_DURATION,
            max=V7_MAX_DURATION,
            tooltip="Length of the generated video in seconds.",
        ),
        IO.Boolean.Input(
            "generate_audio",
            default=True,
            tooltip="Generate a native audio track together with the video.",
        ),
        IO.Int.Input(
            "seed",
            default=42,
            min=0,
            max=2147483647,
            control_after_generate=True,
            tooltip="Seed controls whether the node should re-run; results are non-deterministic regardless of seed.",
        ),
    ]


def _pixverse7_common(model: dict, prompt: str) -> dict:
    return {
        "model": PIXVERSE_MODELS[model["model"]],
        "prompt": prompt,
        "duration": model["duration_seconds"],
        "quality": model["quality"],
        "generate_audio_switch": model["generate_audio"],
        "seed": model["seed"],
    }


class PixverseV7TextToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV7TextToVideoNode",
            display_name="PixVerse V7 Text to Video",
            category="partner/video/PixVerse",
            description="Generates a video of up to 60 seconds from a text prompt with PixVerse V7, "
            "optionally with native audio.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "PixVerse V7",
                            _pixverse7_inputs(
                                aspect_ratio_options=PixverseV6AspectRatio,
                                prompt_tooltip="Prompt for the video generation. Timestamps such as [0s-3s] place "
                                "actions and cuts on the timeline.",
                            ),
                        ),
                    ],
                    tooltip="Model and generation settings.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE_V7,
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        validate_string(model["prompt"], strip_whitespace=True, min_length=1, max_length=V7_MAX_PROMPT_LENGTH)
        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/text/generate",
            PixverseV7TextVideoRequest(
                **_pixverse7_common(model, model["prompt"]),
                aspect_ratio=model["aspect_ratio"],
            ),
        )


class PixverseV7ImageToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV7ImageToVideoNode",
            display_name="PixVerse V7 Image to Video",
            category="partner/video/PixVerse",
            description="Animates an image into a video of up to 60 seconds with PixVerse V7, optionally with "
            "native audio. The output keeps the aspect ratio of the input image.",
            inputs=[
                IO.Image.Input("image"),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "PixVerse V7",
                            _pixverse7_inputs(
                                aspect_ratio_options=None,
                                prompt_tooltip="Optional prompt describing the motion to add to the image.",
                            ),
                        ),
                    ],
                    tooltip="Model and generation settings.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE_V7,
        )

    @classmethod
    async def execute(cls, image: torch.Tensor, model: dict) -> IO.NodeOutput:
        validate_string(model["prompt"], strip_whitespace=False, max_length=V7_MAX_PROMPT_LENGTH)
        validate_image_aspect_ratio(image, (1, 4), (4, 1), strict=False)
        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/img/generate",
            PixverseV7ImageVideoRequest(
                **_pixverse7_common(model, model["prompt"].strip()),
                img_id=await upload_image_to_pixverse(cls, image),
            ),
        )


def _validate_v7_reference_clips(kind: str, durations: dict[str, float]) -> None:
    for name, seconds in durations.items():
        if seconds < V7_MIN_REFERENCE_CLIP_SECONDS:
            raise ValueError(
                f"Reference {kind} '{name}' is {seconds:.2f}s long; "
                f"each reference {kind} must be at least {V7_MIN_REFERENCE_CLIP_SECONDS} seconds."
            )
    total = sum(durations.values())
    if total > V7_MAX_REFERENCE_CLIPS_SECONDS:
        raise ValueError(
            f"Reference {kind} clips total {total:.2f}s; "
            f"PixVerse accepts at most {V7_MAX_REFERENCE_CLIPS_SECONDS} seconds of {kind} references."
        )


class PixverseV7ReferenceToVideoNode(IO.ComfyNode):
    @classmethod
    def define_schema(cls) -> IO.Schema:
        return IO.Schema(
            node_id="PixverseV7ReferenceToVideoNode",
            display_name="PixVerse V7 Reference to Video",
            category="partner/video/PixVerse",
            description="Generates a video of up to 60 seconds from reference images, videos and audio with "
            "PixVerse V7. Name the references in the prompt, for example "
            "'@Image1 dances like @Video1 to the beat of @Audio1'.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "PixVerse V7",
                            [
                                IO.Autogrow.Input(
                                    "images",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Image.Input("image"),
                                        names=[f"image{i}" for i in range(1, V7_MAX_REFERENCE_IMAGES + 1)],
                                        min=0,
                                    ),
                                    tooltip="Reference images for characters, products, scenes or style, "
                                    "named @Image1, @Image2, ... in the prompt.",
                                ),
                                IO.Autogrow.Input(
                                    "videos",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Video.Input("video"),
                                        names=[f"video{i}" for i in range(1, V7_MAX_REFERENCE_CLIPS + 1)],
                                        min=0,
                                    ),
                                    tooltip="Reference videos for motion, camera movement or content to edit, "
                                    "named @Video1, @Video2, ... in the prompt. At least 3 seconds each and "
                                    "at most 30 seconds in total. Their length is billed on top of the output.",
                                ),
                                IO.Autogrow.Input(
                                    "audios",
                                    template=IO.Autogrow.TemplateNames(
                                        IO.Audio.Input("audio"),
                                        names=[f"audio{i}" for i in range(1, V7_MAX_REFERENCE_CLIPS + 1)],
                                        min=0,
                                    ),
                                    tooltip="Reference audio for voices, music or rhythm, named @Audio1, "
                                    "@Audio2, ... in the prompt. At least 3 seconds each and at most 30 seconds "
                                    "in total.",
                                ),
                                *_pixverse7_inputs(
                                    aspect_ratio_options=[*[ratio.value for ratio in PixverseV6AspectRatio], "auto"],
                                    prompt_tooltip="Prompt describing how to use the references, which are named "
                                    "@Image1, @Video1, @Audio1. Optional when only audio is connected.",
                                ),
                            ],
                        ),
                    ],
                    tooltip="Model and generation settings.",
                ),
            ],
            outputs=[IO.Video.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=PRICE_BADGE_PIXVERSE_V7_REFERENCE,
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        images = model.get("images") or {}
        videos = model.get("videos") or {}
        audios = model.get("audios") or {}
        if not images and not videos and not audios:
            raise ValueError("Connect at least one reference image, video or audio.")
        if model["aspect_ratio"] == "auto" and not images and not videos:
            raise ValueError("aspect_ratio 'auto' needs a reference image or video; choose a fixed aspect ratio.")
        validate_string(
            model["prompt"],
            strip_whitespace=True,
            min_length=1 if images or videos else None,
            max_length=V7_MAX_PROMPT_LENGTH,
        )
        _validate_v7_reference_clips("video", {name: video.get_duration() for name, video in videos.items()})
        _validate_v7_reference_clips(
            "audio",
            {name: audio["waveform"].shape[-1] / audio["sample_rate"] for name, audio in audios.items()},
        )
        prompt = _rewrite_reference_tags(
            model["prompt"].strip(), set(images) | set(videos) | set(audios), "image|video|audio"
        )

        video_files = {}
        for name, video in videos.items():
            width, height = video.get_dimensions()
            long_side = max(width, height)
            if long_side > V7_MAX_REFERENCE_VIDEO_SIDE:
                video = downscale_video_to_max_pixels(
                    video, width * height * V7_MAX_REFERENCE_VIDEO_SIDE**2 // long_side**2
                )
            data = BytesIO()
            video.save_to(data, format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
            size = data.getbuffer().nbytes
            if size > V7_MAX_REFERENCE_VIDEO_BYTES:
                raise ValueError(
                    f"Reference video '{name}' is {size / 1024 / 1024:.1f} MB; PixVerse accepts at most 50 MB "
                    "per video. Trim it or lower its resolution."
                )
            video_files[name] = data

        image_references = [
            PixverseImageReference(img_id=await upload_image_to_pixverse(cls, image), ref_name=name)
            for name, image in images.items()
        ]
        video_references = []
        for name, data in video_files.items():
            file_url = await upload_file_to_comfyapi(cls, data, f"{uuid.uuid4()}.mp4", "video/mp4")
            video_references.append(
                PixverseVideoReference(
                    ref_name=name, video_media_id=await _upload_media_to_pixverse(cls, file_url, "video")
                )
            )
        audio_references = [
            PixverseAudioReference(audio_media_id=await upload_audio_to_pixverse(cls, audio), ref_name=name)
            for name, audio in audios.items()
        ]

        return await _pixverse_generate(
            cls,
            "/proxy/pixverse/video/fusion/generate",
            PixverseV7FusionVideoRequest(
                **_pixverse7_common(model, prompt),
                aspect_ratio=model["aspect_ratio"],
                image_references=image_references or None,
                video_references=video_references or None,
                audio_references=audio_references or None,
            ),
        )


class PixVerseExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            PixverseTextToVideoNode,
            PixverseImageToVideoNode,
            PixverseTransitionVideoNode,
            PixverseTemplateNode,
            PixverseV6TextToVideoNode,
            PixverseV6ImageToVideoNode,
            PixverseV6FirstLastFrameNode,
            PixverseV6ExtendVideoNode,
            PixverseV6FusionVideoNode,
            PixverseV7TextToVideoNode,
            PixverseV7ImageToVideoNode,
            PixverseV7ReferenceToVideoNode,
        ]


async def comfy_entrypoint() -> PixVerseExtension:
    return PixVerseExtension()
