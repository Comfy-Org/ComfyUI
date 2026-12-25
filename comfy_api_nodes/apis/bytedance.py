from typing import Any, Literal

from pydantic import BaseModel, Field


class Seedream4Options(BaseModel):
    max_images: int = Field(15)


class Seedream5OptimizePromptOptions(BaseModel):
    thinking: Literal["auto", "enabled", "disabled"] | None = Field(None)
    mode: Literal["standard", "fast"] | None = Field(None)


class Seedream4TaskCreationRequest(BaseModel):
    model: str = Field(...)
    prompt: str = Field(...)
    response_format: str = Field("url")
    image: list[str] | None = Field(None, description="Image URLs")
    size: str = Field(...)
    seed: int = Field(..., ge=0, le=2147483647)
    sequential_image_generation: str | None = Field("disabled")
    sequential_image_generation_options: Seedream4Options | None = Field(Seedream4Options(max_images=15))
    watermark: bool = Field(False)
    output_format: str | None = None
    background: str | None = None
    optimize_prompt_options: Seedream5OptimizePromptOptions | None = None


class Seedream5LayerOptimizePromptOptions(BaseModel):
    mode: Literal["standard", "fast"] = Field(...)


class Seedream55LayerOptions(BaseModel):
    max_images: int = Field(..., ge=2, le=100)


class Seedream5LayerSeparationRequest(BaseModel):
    model: str = Field(...)
    prompt: str | None = Field(None)
    image: str = Field(..., description="Single image URL")
    size: str = Field("auto")
    seed: int = Field(..., ge=0, le=2147483647)
    response_format: str = Field("url")
    output_format: str = Field("png")
    layer_decomposition: bool = Field(True)
    watermark: bool = Field(False)
    optimize_prompt_options: Seedream5LayerOptimizePromptOptions | None = Field(None)
    layer_decomposition_options: Seedream55LayerOptions | None = Field(None)


class ImageTaskCreationResponse(BaseModel):
    model: str = Field(...)
    created: int = Field(..., description="Unix timestamp (in seconds) indicating time when the request was created.")
    data: list = Field([], description="Contains information about the generated image(s).")
    error: dict = Field({}, description="Contains `code` and `message` fields in case of error.")


class TaskTextContent(BaseModel):
    type: str = Field("text")
    text: str = Field(...)


class TaskImageContentUrl(BaseModel):
    url: str = Field(...)


class TaskImageContent(BaseModel):
    type: str = Field("image_url")
    image_url: TaskImageContentUrl = Field(...)
    role: Literal["first_frame", "last_frame", "reference_image"] | None = Field(None)


class TaskVideoContentUrl(BaseModel):
    url: str = Field(...)


class TaskVideoContent(BaseModel):
    type: str = Field("video_url")
    video_url: TaskVideoContentUrl = Field(...)
    role: str = Field("reference_video")


class TaskAudioContentUrl(BaseModel):
    url: str = Field(...)


class TaskAudioContent(BaseModel):
    type: str = Field("audio_url")
    audio_url: TaskAudioContentUrl = Field(...)
    role: str = Field("reference_audio")


class TaskDraftTaskContentTask(BaseModel):
    id: str = Field(...)


class TaskDraftTaskContent(BaseModel):
    type: str = Field("draft_task")
    draft_task: TaskDraftTaskContentTask = Field(...)


class Text2VideoTaskCreationRequest(BaseModel):
    model: str = Field(...)
    content: list[TaskTextContent] = Field(..., min_length=1)
    generate_audio: bool | None = Field(...)


class Image2VideoTaskCreationRequest(BaseModel):
    model: str = Field(...)
    content: list[TaskTextContent | TaskImageContent] = Field(..., min_length=2)
    generate_audio: bool | None = Field(...)


class Seedance2TaskCreationRequest(BaseModel):
    model: str = Field(...)
    content: list[
        TaskTextContent | TaskImageContent | TaskVideoContent | TaskAudioContent | TaskDraftTaskContent
    ] = Field(..., min_length=1)
    generate_audio: bool | None = Field(None)
    resolution: str | None = Field(None)
    ratio: str | None = Field(None)
    duration: int | None = Field(None)
    seed: int | None = Field(None, ge=0, le=2147483647)
    watermark: bool | None = Field(None)
    output_format: str | None = Field(None)
    omni_reference_task_type: str | None = Field(None, description="One of: auto, reference, edit, extend.")
    draft: bool | None = Field(None)


class TaskCreationResponse(BaseModel):
    id: str = Field(...)


class TaskStatusError(BaseModel):
    code: str = Field(...)
    message: str = Field(...)


class TaskStatusResult(BaseModel):
    video_url: str = Field(...)


class TaskStatusUsage(BaseModel):
    completion_tokens: int = Field(0)
    total_tokens: int = Field(0)


class TaskStatusResponse(BaseModel):
    id: str = Field(...)
    model: str = Field(...)
    status: Literal["queued", "running", "cancelled", "succeeded", "failed"] = Field(...)
    error: TaskStatusError | None = Field(None)
    content: TaskStatusResult | None = Field(None)
    usage: TaskStatusUsage | None = Field(None)


class GetAssetResponse(BaseModel):
    id: str = Field(...)
    name: str | None = Field(None)
    url: str | None = Field(None)
    asset_type: str = Field(...)
    group_id: str = Field(...)
    status: str = Field(...)
    error: TaskStatusError | None = Field(None)


class SeedanceCreateVisualValidateSessionResponse(BaseModel):
    session_id: str = Field(...)
    h5_link: str = Field(...)


class SeedanceGetVisualValidateSessionResponse(BaseModel):
    session_id: str = Field(...)
    status: str = Field(...)
    group_id: str | None = Field(None)
    error_code: str | None = Field(None)
    error_message: str | None = Field(None)


class SeedanceCreateAssetRequest(BaseModel):
    group_id: str = Field(...)
    url: str = Field(...)
    asset_type: str = Field(...)
    name: str | None = Field(None, max_length=64)
    project_name: str | None = Field(None)


class SeedanceCreateAssetResponse(BaseModel):
    asset_id: str = Field(...)


class SeedanceVirtualLibraryCreateAssetRequest(BaseModel):
    url: str = Field(..., description="Publicly accessible URL of the asset to upload.")
    hash: str = Field(..., description="Dedup key. Re-submitting the same hash returns the existing asset id.")
    asset_type: str | None = Field(None, description="BytePlus asset type. Defaults to Image server-side when omitted.")


RECOMMENDED_PRESETS_SEEDREAM_4 = [
    ("2048x2048 (1:1)", 2048, 2048),
    ("2304x1728 (4:3)", 2304, 1728),
    ("1728x2304 (3:4)", 1728, 2304),
    ("2560x1440 (16:9)", 2560, 1440),
    ("1440x2560 (9:16)", 1440, 2560),
    ("2496x1664 (3:2)", 2496, 1664),
    ("1664x2496 (2:3)", 1664, 2496),
    ("3024x1296 (21:9)", 3024, 1296),
    ("3072x3072 (1:1)", 3072, 3072),
    ("4096x4096 (1:1)", 4096, 4096),
    ("Custom", None, None),
]

_PRESETS_SEEDREAM_1K = [
    ("(1K) 1024x1024 (1:1)", 1024, 1024),
    ("(1K) 864x1152 (3:4)", 864, 1152),
    ("(1K) 1152x864 (4:3)", 1152, 864),
    ("(1K) 1312x736 (16:9)", 1312, 736),
    ("(1K) 736x1312 (9:16)", 736, 1312),
    ("(1K) 832x1248 (2:3)", 832, 1248),
    ("(1K) 1248x832 (3:2)", 1248, 832),
    ("(1K) 1568x672 (21:9)", 1568, 672),
]

_PRESETS_SEEDREAM_2K = [
    ("(2K) 2048x2048 (1:1)", 2048, 2048),
    ("(2K) 1728x2304 (3:4)", 1728, 2304),
    ("(2K) 2304x1728 (4:3)", 2304, 1728),
    ("(2K) 2848x1600 (16:9)", 2848, 1600),
    ("(2K) 1600x2848 (9:16)", 1600, 2848),
    ("(2K) 1664x2496 (2:3)", 1664, 2496),
    ("(2K) 2496x1664 (3:2)", 2496, 1664),
    ("(2K) 3136x1344 (21:9)", 3136, 1344),
]

_PRESETS_SEEDREAM_3K = [
    ("(3K) 3072x3072 (1:1)", 3072, 3072),
    ("(3K) 2592x3456 (3:4)", 2592, 3456),
    ("(3K) 3456x2592 (4:3)", 3456, 2592),
    ("(3K) 4096x2304 (16:9)", 4096, 2304),
    ("(3K) 2304x4096 (9:16)", 2304, 4096),
    ("(3K) 2496x3744 (2:3)", 2496, 3744),
    ("(3K) 3744x2496 (3:2)", 3744, 2496),
    ("(3K) 4704x2016 (21:9)", 4704, 2016),
]

_PRESETS_SEEDREAM_4K = [
    ("(4K) 4096x4096 (1:1)", 4096, 4096),
    ("(4K) 3520x4704 (3:4)", 3520, 4704),
    ("(4K) 4704x3520 (4:3)", 4704, 3520),
    ("(4K) 5504x3040 (16:9)", 5504, 3040),
    ("(4K) 3040x5504 (9:16)", 3040, 5504),
    ("(4K) 3328x4992 (2:3)", 3328, 4992),
    ("(4K) 4992x3328 (3:2)", 4992, 3328),
    ("(4K) 6240x2656 (21:9)", 6240, 2656),
]

_CUSTOM_PRESET = [("Custom", None, None)]

SEEDREAM_AUTO_SIZES = {
    "(1K) Auto": "1K",
    "(1.5K) Auto": "1.5K",
    "(2K) Auto": "2K",
}

RECOMMENDED_PRESETS_SEEDREAM_5_PRO = (
    _PRESETS_SEEDREAM_1K + _PRESETS_SEEDREAM_2K + _CUSTOM_PRESET
)
RECOMMENDED_PRESETS_SEEDREAM_5_FLASH = [
    ("(1K) 1024x1024 (1:1)", 1024, 1024),
    ("(1K) 864x1152 (3:4)", 864, 1152),
    ("(1K) 1152x864 (4:3)", 1152, 864),
    ("(1K) 1424x800 (16:9)", 1424, 800),
    ("(1K) 800x1424 (9:16)", 800, 1424),
    ("(1K) 832x1248 (2:3)", 832, 1248),
    ("(1K) 1248x832 (3:2)", 1248, 832),
    ("(1K) 1568x672 (21:9)", 1568, 672),
    ("(1.5K) 1536x1536 (1:1)", 1536, 1536),
    ("(1.5K) 1344x1792 (3:4)", 1344, 1792),
    ("(1.5K) 1792x1344 (4:3)", 1792, 1344),
    ("(1.5K) 2048x1152 (16:9)", 2048, 1152),
    ("(1.5K) 1152x2048 (9:16)", 1152, 2048),
    ("(1.5K) 1248x1872 (2:3)", 1248, 1872),
    ("(1.5K) 1872x1248 (3:2)", 1872, 1248),
    ("(1.5K) 2352x1008 (21:9)", 2352, 1008),
    ("(2K) 2048x2048 (1:1)", 2048, 2048),
    ("(2K) 1776x2368 (3:4)", 1776, 2368),
    ("(2K) 2368x1776 (4:3)", 2368, 1776),
    ("(2K) 2816x1584 (16:9)", 2816, 1584),
    ("(2K) 1584x2816 (9:16)", 1584, 2816),
    ("(2K) 1664x2496 (2:3)", 1664, 2496),
    ("(2K) 2496x1664 (3:2)", 2496, 1664),
    ("(2K) 3136x1344 (21:9)", 3136, 1344),
] + _CUSTOM_PRESET
RECOMMENDED_PRESETS_SEEDREAM_5_5 = [
    ("(1K) 1024x1024 (1:1)", 1024, 1024),
    ("(1K) 880x1184 (3:4)", 880, 1184),
    ("(1K) 1184x880 (4:3)", 1184, 880),
    ("(1K) 1360x768 (16:9)", 1360, 768),
    ("(1K) 768x1360 (9:16)", 768, 1360),
    ("(1K) 832x1248 (2:3)", 832, 1248),
    ("(1K) 1248x832 (3:2)", 1248, 832),
    ("(1K) 1568x672 (21:9)", 1568, 672),
    ("(1.5K) 1536x1536 (1:1)", 1536, 1536),
    ("(1.5K) 1328x1776 (3:4)", 1328, 1776),
    ("(1.5K) 1776x1328 (4:3)", 1776, 1328),
    ("(1.5K) 2048x1152 (16:9)", 2048, 1152),
    ("(1.5K) 1152x2048 (9:16)", 1152, 2048),
    ("(1.5K) 1248x1888 (2:3)", 1248, 1888),
    ("(1.5K) 1888x1248 (3:2)", 1888, 1248),
    ("(1.5K) 2352x1008 (21:9)", 2352, 1008),
    ("(2K) 2048x2048 (1:1)", 2048, 2048),
    ("(2K) 1776x2368 (3:4)", 1776, 2368),
    ("(2K) 2368x1776 (4:3)", 2368, 1776),
    ("(2K) 2736x1536 (16:9)", 2736, 1536),
    ("(2K) 1536x2736 (9:16)", 1536, 2736),
    ("(2K) 1680x2512 (2:3)", 1680, 2512),
    ("(2K) 2512x1680 (3:2)", 2512, 1680),
    ("(2K) 3136x1344 (21:9)", 3136, 1344),
    ("(4K) 2880x2880 (1:1)", 2880, 2880),
    ("(4K) 2448x3264 (3:4)", 2448, 3264),
    ("(4K) 3264x2448 (4:3)", 3264, 2448),
    ("(4K) 3840x2160 (16:9)", 3840, 2160),
    ("(4K) 2160x3840 (9:16)", 2160, 3840),
    ("(4K) 2336x3504 (2:3)", 2336, 3504),
    ("(4K) 3504x2336 (3:2)", 3504, 2336),
    ("(4K) 4368x1872 (21:9)", 4368, 1872),
] + _CUSTOM_PRESET
RECOMMENDED_PRESETS_SEEDREAM_5_LITE = (
    _PRESETS_SEEDREAM_2K + _PRESETS_SEEDREAM_3K + _PRESETS_SEEDREAM_4K + _CUSTOM_PRESET
)
RECOMMENDED_PRESETS_SEEDREAM_4_5 = (
    _PRESETS_SEEDREAM_2K + _PRESETS_SEEDREAM_4K + _CUSTOM_PRESET
)
RECOMMENDED_PRESETS_SEEDREAM_4_0 = (
    _PRESETS_SEEDREAM_1K + _PRESETS_SEEDREAM_2K + _PRESETS_SEEDREAM_4K + _CUSTOM_PRESET
)

# Seedance 2.0 reference video pixel count limits per model and output resolution.
SEEDANCE2_REF_VIDEO_PIXEL_LIMITS = {
    "dreamina-seedance-2-0-260128": {
        "480p": {"min": 409_600, "max": 927_408},
        "720p": {"min": 409_600, "max": 927_408},
        "1080p": {"min": 409_600, "max": 2_073_600},
    },
    "dreamina-seedance-2-0-fast-260128": {
        "480p": {"min": 409_600, "max": 927_408},
        "720p": {"min": 409_600, "max": 927_408},
    },
    "dreamina-seedance-2-0-mini": {
        "480p": {"min": 409_600, "max": 927_408},
        "720p": {"min": 409_600, "max": 927_408},
    },
    "dreamina-seedance-2-5-260628": {
        "480p": {"min": 409_600, "max": 8_295_044},
        "720p": {"min": 409_600, "max": 8_295_044},
        "1080p": {"min": 409_600, "max": 8_295_044},
        "4k": {"min": 409_600, "max": 8_295_044},
    },
    "dreamina-seedance-2-5-flash-261115": {
        "480p": {"min": 407_696, "max": 8_295_044},
        "720p": {"min": 407_696, "max": 8_295_044},
    },
    "dreamina-seedance-2-6-261215": {
        "720p": {"min": 407_696, "max": 8_847_360},
        "1080p": {"min": 407_696, "max": 8_847_360},
        "4k": {"min": 407_696, "max": 8_847_360},
    },
    "dreamina-seedance-2-6-flash-261215": {
        "480p": {"min": 407_696, "max": 8_847_360},
        "720p": {"min": 407_696, "max": 8_847_360},
        "1080p": {"min": 407_696, "max": 8_847_360},
    },
}

SEEDANCE2_REFERENCE_LIMITS_DEFAULT = {
    "max_images": 9,
    "max_videos": 3,
    "max_audios": 3,
    "max_total_seconds": 15.1,
}
SEEDANCE2_REFERENCE_LIMITS = {
    "dreamina-seedance-2-5-260628": {
        "max_images": 30,
        "max_videos": 10,
        "max_audios": 10,
        "max_total_seconds": 30.1,
    },
    "dreamina-seedance-2-5-flash-261115": {
        "max_images": 10,
        "max_videos": 5,
        "max_audios": 5,
        "max_total_seconds": 30.1,
    },
    "dreamina-seedance-2-6-261215": {
        "max_images": 30,
        "max_videos": 10,
        "max_audios": 10,
        "max_total_seconds": 30.1,
    },
    "dreamina-seedance-2-6-flash-261215": {
        "max_images": 10,
        "max_videos": 5,
        "max_audios": 5,
        "max_total_seconds": 30.1,
    },
}


def seedance2_reference_limits(model_id: str) -> dict:
    return SEEDANCE2_REFERENCE_LIMITS.get(model_id, SEEDANCE2_REFERENCE_LIMITS_DEFAULT)

# The time in this dictionary are given for 10 seconds duration.
VIDEO_TASKS_EXECUTION_TIME = {
    "seedance-1-0-pro-250528": {
        "480p": 70,
        "720p": 85,
        "1080p": 115,
    },
    "seedance-1-0-pro-fast-251015": {
        "480p": 50,
        "720p": 65,
        "1080p": 100,
    },
    "seedance-1-5-pro-251215": {
        "480p": 80,
        "720p": 100,
        "1080p": 150,
    },
}


class SeedAudioConfig(BaseModel):
    format: str = Field(default="mp3")
    sample_rate: int = Field(default=24000)
    speech_rate: int = Field(default=0)
    loudness_rate: int = Field(default=0)
    pitch_rate: int = Field(default=0)


class SeedAudioReference(BaseModel):
    speaker: str | None = Field(default=None)
    audio_data: str | None = Field(default=None)
    audio_url: str | None = Field(default=None)
    image_data: str | None = Field(default=None)
    image_url: str | None = Field(default=None)


class SeedAudioRequest(BaseModel):
    model: str = Field(default="seed-audio-1.0")
    text_prompt: str = Field(...)
    references: list[SeedAudioReference] | None = Field(default=None)
    audio_config: SeedAudioConfig = Field(default_factory=SeedAudioConfig)
    watermark: dict[str, Any] = Field(default_factory=dict)


class SeedAudioResponse(BaseModel):
    audio: str | None = Field(default=None)
    url: str | None = Field(default=None)
    duration: float | None = Field(default=None)
    original_duration: float | None = Field(default=None)
    code: int | None = Field(default=None)
    message: str | None = Field(default=None)


class SeedAudio15MediaUrl(BaseModel):
    url: str = Field(...)


class SeedAudio15Content(BaseModel):
    type: str = Field(...)
    text: str | None = Field(default=None)
    audio_url: SeedAudio15MediaUrl | None = Field(default=None)
    image_url: SeedAudio15MediaUrl | None = Field(default=None)
    video_url: SeedAudio15MediaUrl | None = Field(default=None)
    role: str | None = Field(default=None)


class SeedAudio15AudioConfig(BaseModel):
    speech_rate: int | None = Field(default=None)
    pitch_rate: int = Field(...)


class SeedAudio15Glossary(BaseModel):
    source: str = Field(...)
    target: str = Field(...)


class SeedAudio15CustomSubtitle(BaseModel):
    format: str = Field(...)
    url: str = Field(...)


class SeedAudio15DubbingConfig(BaseModel):
    target_language: str = Field(...)
    glossaries: list[SeedAudio15Glossary] | None = Field(default=None)
    custom_subtitle: SeedAudio15CustomSubtitle | None = Field(default=None)
    dialogue_enhancement: str = Field(...)


class SeedAudio15Request(BaseModel):
    content: list[SeedAudio15Content] = Field(...)
    include: list[str] | None = Field(default=None)
    audio_config: SeedAudio15AudioConfig | None = Field(default=None)
    dubbing_config: SeedAudio15DubbingConfig | None = Field(default=None)


class SeedAudio15Audio(BaseModel):
    url: str = Field(...)
    type: str | None = Field(default=None)


class SeedAudio15Subtitle(BaseModel):
    format: str | None = Field(default=None)
    url: str = Field(...)


class SeedAudio15Output(BaseModel):
    audios: list[SeedAudio15Audio] = Field(default_factory=list)
    video_url: str | None = Field(default=None)
    subtitles: list[SeedAudio15Subtitle] = Field(default_factory=list)
    subtitles_source: list[SeedAudio15Subtitle] = Field(default_factory=list)


class SeedAudio15Response(BaseModel):
    content: SeedAudio15Output = Field(...)


class SeedTTS3OutputFormat(BaseModel):
    format: str = Field(...)
    sample_rate: int = Field(...)
    bit_rate: int = Field(...)


class SeedTTS3VoiceSettings(BaseModel):
    speed: float = Field(...)
    volume: float = Field(...)
    pitch: int = Field(...)


class SeedTTS3Request(BaseModel):
    voice_id: str = Field(...)
    text: str = Field(...)
    language_code: str = Field(...)
    output_format: SeedTTS3OutputFormat = Field(...)
    voice_settings: SeedTTS3VoiceSettings = Field(...)
    enable_markdown_filter: bool = Field(...)
    enable_subtitle: bool = Field(...)


class SeedTTS3Word(BaseModel):
    word: str = Field(...)
    startTime: float = Field(...)
    endTime: float = Field(...)


class SeedTTS3Error(BaseModel):
    code: str | None = Field(None)
    message: str | None = Field(None)


class SeedTTS3Event(BaseModel):
    event: str = Field(...)
    audio: str | None = Field(None)
    text: str | None = Field(None)
    words: list[SeedTTS3Word] = Field(default_factory=list)
    error: SeedTTS3Error | None = Field(None)


class Seed3DImageContent(BaseModel):
    type: str = Field("image_url")
    image_url: TaskImageContentUrl = Field(...)
    role: str = Field(...)


class Seed3DRequest(BaseModel):
    content: list[Seed3DImageContent] = Field(...)
    geometry_quality: str = Field(...)
    face: int = Field(...)
    geometry_detail: str | None = Field(None)
    texture: bool = Field(...)
    texture_resolution: str | None = Field(None)
    file_format: str = Field(...)


class Seed3DResultContent(BaseModel):
    file_url: str = Field(...)


class Seed3DResponse(BaseModel):
    content: Seed3DResultContent = Field(...)


class MediaKitVideoEnhanceRequest(BaseModel):
    video_url: str = Field(...)
    tool_version: str = Field(...)
    scene: str | None = Field(None)
    enhance_style: str | None = Field(None)
    resolution: str | None = Field(None)
    resolution_limit: int | None = Field(None)
    fps: float | None = Field(None)
    bitrate_level: str = Field(...)


class MediaKitError(BaseModel):
    code: str | None = Field(None)
    type: str | None = Field(None)
    message: str | None = Field(None)
    param: str | None = Field(None)


class MediaKitTaskCreateResponse(BaseModel):
    success: bool = Field(...)
    task_id: str | None = Field(None)
    request_id: str | None = Field(None)
    error: MediaKitError | None = Field(None)


class MediaKitTaskResult(BaseModel):
    video_url: str = Field(...)
    duration: float | None = Field(None)
    fps: float | None = Field(None)
    resolution: str | None = Field(None)
    tool_version: str | None = Field(None)


class MediaKitTaskResponse(BaseModel):
    success: bool = Field(...)
    task_id: str | None = Field(None)
    task_type: str | None = Field(None)
    status: str | None = Field(None)
    result: MediaKitTaskResult | None = Field(None)
    error: MediaKitError | None = Field(None)


class OmniHumanTaskRequest(BaseModel):
    image_urls: list[str] = Field(...)
    audio_url: str = Field(...)
    prompt: str | None = Field(None)
    enable_watermark: bool = Field(...)


class OmniHumanTaskData(BaseModel):
    task_id: str | None = Field(None)
    status: str | None = Field(None)
    video_url: str | None = Field(None)


class OmniHumanTaskResponse(BaseModel):
    code: int | str | None = Field(None)
    message: str | None = Field(None)
    data: OmniHumanTaskData | None = Field(None)


SEED_TTS_3_VOICES: list[tuple[str, str]] = [
    ("multi_female_dina_v3_uranus_bigtts", "Dina (Female, Arabic, Egyptian)"),
    ("multi_female_fatma_v3_uranus_bigtts", "Fatma (Female, Arabic, Standard Arabic)"),
    ("multi_male_emohamoo_v3_uranus_bigtts", "Karim (Male, Arabic)"),
    ("multi_female_csrihab_v3_uranus_bigtts", "Rania (Female, Arabic)"),
    ("multi_female_rmya_v3_uranus_bigtts", "Rmya (Female, Arabic)"),
    ("multi_female_cs612_v3_uranus_bigtts", "Yasmin (Female, Arabic)"),
    ("multi_male_youssef_v3_uranus_bigtts", "Youssef (Male, Arabic, Standard Arabic)"),
    ("multi_male_cantonesemalevoicedb_3_v3_uranus_bigtts", "Xiao Bin (Male, Cantonese, Hong Kong)"),
    ("multi_female_cantonesefemalevoicedb_4_v3_uranus_bigtts", "Xiao Jie (Female, Cantonese, Hong Kong)"),
    ("multi_male_wennuanahu_v3_uranus_bigtts", "Ah Hu (Male, Chinese)"),
    ("multi_male_aojiaobazong_v3_uranus_bigtts", "Bazong (Male, Chinese)"),
    ("multi_female_cancan_v3_uranus_bigtts", "Cancan (Female, Chinese)"),
    ("multi_female_tvbnv_v3_uranus_bigtts", "Chan Ka (Female, Chinese)"),
    ("multi_female_chanmeinv_v3_uranus_bigtts", "Chanmei (Female, Chinese)"),
    ("multi_male_gaolengchenwen_v3_uranus_bigtts", "Chen Jing (Male, Chinese)"),
    ("multi_female_qinqienv_v3_uranus_bigtts", "Chen Qing (Female, Chinese)"),
    ("multi_female_wenroumama_v3_uranus_bigtts", "Chen Rou (Female, Chinese)"),
    ("multi_male_wenrouxiaoge_v3_uranus_bigtts", "Chen Wen (Male, Chinese)"),
    ("multi_female_sichuandialectfemalevoicedb_3_v3_uranus_bigtts", "Chuan Mei (Female, Chinese, Sichuan dialect)"),
    ("multi_female_chunribu_v3_uranus_bigtts", "Chunribu (Female, Chinese)"),
    ("multi_male_cixingjieshuonan_v3_uranus_bigtts", "Cixing Jieshuo (Male, Chinese)"),
    ("multi_male_dayi_v3_uranus_bigtts", "Da Yi (Male, Chinese)"),
    ("multi_male_dongfanghaoran_v3_uranus_bigtts", "Dongfang Haoran (Male, Chinese)"),
    ("multi_male_fanjuanqingnian_v3_uranus_bigtts", "Fanjuan Qingnian (Male, Chinese)"),
    ("multi_female_gaolengyujie_v3_uranus_bigtts", "Gao Leng (Female, Chinese)"),
    ("multi_female_popo_v3_uranus_bigtts", "Granny Chen (Female, Chinese)"),
    ("multi_female_gujie_v3_uranus_bigtts", "Gu Jie (Female, Chinese)"),
    ("multi_male_tiancaitongsheng_v3_uranus_bigtts", "Gu Tian (Male, Chinese)"),
    ("multi_male_guanggaojieshuo_v3_uranus_bigtts", "Gu Yan (Male, Chinese)"),
    ("multi_female_xiaohe_taiwan_v3_uranus_bigtts", "He Xiaoyu (Female, Chinese)"),
    ("multi_female_nvleishen_v3_uranus_bigtts", "Jane Foster (Female, Chinese)"),
    ("multi_female_jitangmei_v3_uranus_bigtts", "Ji Mei (Female, Chinese)"),
    ("multi_female_jitangnv_v3_uranus_bigtts", "Ji Xin (Female, Chinese)"),
    ("multi_female_jiaochuannv_v3_uranus_bigtts", "Jiao Yin (Female, Chinese)"),
    ("multi_male_kailangdidi_v3_uranus_bigtts", "Kai Le (Male, Chinese)"),
    ("multi_female_kailangjiejie_v3_uranus_bigtts", "Kai Xin (Female, Chinese)"),
    ("multi_male_kailangxuezhang_v3_uranus_bigtts", "Kai Yang (Male, Chinese)"),
    ("multi_male_huolixiaoge_v3_uranus_bigtts", "Li Huo (Male, Chinese)"),
    ("multi_male_liangsangmengzai_v3_uranus_bigtts", "Liang Zai (Male, Chinese)"),
    ("multi_female_sajiaoxuemei_v3_uranus_bigtts", "Lin Jiaojiao (Female, Chinese)"),
    ("multi_female_qingxinnvsheng_v3_uranus_bigtts", "Lin Qingxin (Female, Chinese)"),
    ("multi_female_shaoergushi_v3_uranus_bigtts", "Lin Tong (Female, Chinese)"),
    ("multi_female_linxiao_v3_uranus_bigtts", "Lin Xiao (Female, Chinese)"),
    ("multi_male_linjiananhai_v3_uranus_bigtts", "Lin Xiaojun (Male, Chinese)"),
    ("multi_female_linjianvhai_v3_uranus_bigtts", "Lin Xiaomei (Female, Chinese)"),
    ("multi_female_tiexinnvsheng_v3_uranus_bigtts", "Lin Zhixin (Female, Chinese)"),
    ("multi_female_zhixingnv_v3_uranus_bigtts", "Lin Zhiya (Female, Chinese)"),
    ("multi_female_wenroucuishou_lingling_v3_uranus_bigtts", "Ling Ling (Female, Chinese)"),
    ("multi_female_lingling_v3_uranus_bigtts", "Lingling (Female, Chinese)"),
    ("multi_female_liuchangnv_v3_uranus_bigtts", "Liu Chang (Female, Chinese)"),
    ("multi_male_liufei2_v3_uranus_bigtts", "Liu Fei (Male, Chinese)"),
    ("multi_male_lubanqihao_v3_uranus_bigtts", "Luban Seven (Male, Chinese)"),
    ("multi_female_wenjingmaomao_v3_uranus_bigtts", "Maomao (Female, Chinese)"),
    ("multi_female_meilinvyou_v3_uranus_bigtts", "Mei Lin (Female, Chinese)"),
    ("multi_male_naiqimengwa_v3_uranus_bigtts", "Meng Bao (Male, Chinese)"),
    ("multi_female_mengyatou_v3_uranus_bigtts", "Meng Ya (Female, Chinese)"),
    ("multi_male_lanyinmianbao_v3_uranus_bigtts", "Mianbao (Male, Chinese)"),
    ("multi_female_mizai_v3_uranus_bigtts", "Mizai (Female, Chinese)"),
    ("multi_male_qingshuangnanda_v3_uranus_bigtts", "Nan Da (Male, Chinese)"),
    ("multi_female_kefunvsheng_v3_uranus_bigtts", "Nuan Yang (Female, Chinese)"),
    ("multi_female_peiqi_v3_uranus_bigtts", "Peppa Pig (Female, Chinese)"),
    ("multi_female_qiaopinv_v3_uranus_bigtts", "Qiao Ling (Female, Chinese)"),
    ("multi_male_qingcang_v3_uranus_bigtts", "Qing Cang (Male, Chinese)"),
    ("multi_male_baqiqingshu_v3_uranus_bigtts", "Qingshu (Male, Chinese)"),
    ("multi_male_silang_v3_uranus_bigtts", "Shi Lang (Male, Chinese)"),
    ("multi_female_shuangkuaisisi_v3_uranus_bigtts", "Sisi (Female, Chinese)"),
    ("multi_female_zh_sophie_v3_uranus_bigtts", "Sophie (Female, Chinese)"),
    ("multi_female_roumeinvyou_v3_uranus_bigtts", "Su Rou (Female, Chinese)"),
    ("multi_female_wenroushunv_v3_uranus_bigtts", "Su Wan (Female, Chinese)"),
    ("multi_female_gufengshaoyu_v3_uranus_bigtts", "Su Yu (Female, Chinese)"),
    ("multi_male_sunwukong_v3_uranus_bigtts", "Sun Wukong (Male, Chinese)"),
    ("multi_male_tangseng_v3_uranus_bigtts", "Tang Sanzang (Male, Chinese)"),
    ("multi_female_tianmeitaozi_v3_uranus_bigtts", "Taozi (Female, Chinese)"),
    ("multi_female_yingyujiaoxue_v3_uranus_bigtts", "Tina (Female, Chinese)"),
    ("multi_female_tuanzi_v3_uranus_bigtts", "Tuanzi (Female, Chinese)"),
    ("multi_female_vv_v3_uranus_bigtts", "Vivi (Female, Chinese)"),
    ("multi_female_vv_xi_v3_uranus_bigtts", "Vivi Xi (Female, Chinese)"),
    ("multi_female_jietingkefu_wanjun_v3_uranus_bigtts", "Wan Jun (Female, Chinese)"),
    ("multi_male_ruyaqingnian_v3_uranus_bigtts", "Wen Yu (Male, Chinese)"),
    ("multi_female_wuzetian_v3_uranus_bigtts", "Wu Zetian (Female, Chinese)"),
    ("multi_male_kuailexiaodong_v3_uranus_bigtts", "Xiao Dong (Male, Chinese)"),
    ("multi_female_xiaohe_v3_uranus_bigtts", "Xiao He (Female, Chinese)"),
    ("multi_female_huoliyingxiao_nv_v3_uranus_bigtts", "Xiao Man (Female, Chinese)"),
    ("multi_male_jieshuoxiaoming_v3_uranus_bigtts", "Xiao Ming (Male, Chinese)"),
    ("multi_female_yingxiaokefu_xiaonan_v3_uranus_bigtts", "Xiao Nan (Female, Chinese)"),
    ("multi_female_henandialectfemalevoicedb_1_v3_uranus_bigtts", "Xiao Ni (Female, Chinese, Henan dialect)"),
    ("multi_male_taocheng_v3_uranus_bigtts", "Xiao Tian (Male, Chinese)"),
    ("multi_female_changshadialectfemalevoicedb_1_v3_uranus_bigtts", "Xiao Xiang (Female, Chinese, Changsha dialect)"),
    ("multi_female_xiaoxue_v3_uranus_bigtts", "Xiao Xue (Female, Chinese)"),
    ("multi_female_wenrouxiaoya_v3_uranus_bigtts", "Xiao Ya (Female, Chinese)"),
    ("multi_female_tianmeixiaoyuan_v3_uranus_bigtts", "Xiao Yuan (Female, Chinese)"),
    ("multi_female_xinlingjitang_v3_uranus_bigtts", "Xinling Jitang (Female, Chinese)"),
    ("multi_male_xionger_v3_uranus_bigtts", "Xiong Er (Male, Chinese)"),
    ("multi_male_xuanyijieshuo_v3_uranus_bigtts", "Xuanyi Jieshuo (Male, Chinese)"),
    ("multi_male_yangguangqingnian_v3_uranus_bigtts", "Yangguang Qingnian (Male, Chinese)"),
    ("multi_male_shenyeboke_v3_uranus_bigtts", "Ye An (Male, Chinese)"),
    ("multi_male_ruyayichen_v3_uranus_bigtts", "Yi Chen (Male, Chinese)"),
    ("multi_female_ganmaodianyin_v3_uranus_bigtts", "Yin Jie (Female, Chinese)"),
    ("multi_female_yingtaowanzi_v3_uranus_bigtts", "Yingtao Wanzi (Female, Chinese)"),
    ("multi_female_zhishuaiyingzi_v3_uranus_bigtts", "Yingzi (Female, Chinese)"),
    ("multi_male_yizhipiannan_v3_uranus_bigtts", "Yizhipian (Male, Chinese)"),
    ("multi_male_youyoujunzi_v3_uranus_bigtts", "Youyou Junzi (Male, Chinese)"),
    ("multi_male_yuanboxiaoshu_v3_uranus_bigtts", "Yuanbo Xiaoshu (Male, Chinese)"),
    ("multi_female_tianmeiyueyue_v3_uranus_bigtts", "Yueyue (Female, Chinese)"),
    ("multi_male_m191_v3_uranus_bigtts", "Yun Zhou (Male, Chinese)"),
    ("multi_male_zhubajie_v3_uranus_bigtts", "Zhu Bajie (Male, Chinese)"),
    ("multi_male_zhuangzhou_v3_uranus_bigtts", "Zhuang Zhou (Male, Chinese)"),
    ("multi_male_shaonianzixin_v3_uranus_bigtts", "Zi Xin (Male, Chinese)"),
    ("multi_female_qingchezizi_v3_uranus_bigtts", "Zizi (Female, Chinese)"),
    ("multi_male_bruce_v3_uranus_bigtts", "Adrian (Male, English, American)"),
    ("multi_male_alberto_v3_uranus_bigtts", "Alberto (Male, English, American)"),
    ("multi_male_alex_v3_uranus_bigtts", "Alex (Male, English, American)"),
    ("multi_male_csandycross_v3_uranus_bigtts", "Alfie (Male, English, British)"),
    ("multi_male_father-christmas_v3_uranus_bigtts", "Alfred (Male, English, British)"),
    ("multi_female_tina_v3_uranus_bigtts", "Alice (Female, English, American)"),
    ("multi_male_jamaukaudiobook_v3_uranus_bigtts", "Alistair (Male, English, British)"),
    ("multi_female_allison_v3_uranus_bigtts", "Allison (Female, English, American)"),
    ("multi_male_andyukaudiobook_v3_uranus_bigtts", "Barnaby (Male, English, British)"),
    ("multi_male_hades_v3_uranus_bigtts", "Beau (Male, English, American)"),
    ("multi_male_bill_jones_corey_v3_uranus_bigtts", "Bill (Male, English, American)"),
    ("multi_female_nadia_v3_uranus_bigtts", "Blair (Female, English, American)"),
    ("multi_male_jidongchuanjiaoshi_v3_uranus_bigtts", "Blaze (Male, English, American)"),
    ("multi_male_cowboy-bob_v3_uranus_bigtts", "Bob (Male, English, American)"),
    ("multi_female_brittney_v3_uranus_bigtts", "Brittney (Female, English, American)"),
    ("multi_male_csben_v3_uranus_bigtts", "Callum (Male, English, British)"),
    ("multi_female_authoritative-british_v3_uranus_bigtts", "Charlotte (Female, English, British)"),
    ("multi_male_michael-mouse_v3_uranus_bigtts", "Chip (Male, English, American)"),
    ("multi_male_valentino_corey_v3_uranus_bigtts", "Clark (Male, English, American)"),
    ("multi_male_adnick_v3_uranus_bigtts", "Colin (Male, English, American)"),
    ("multi_female_dacey_v3_uranus_bigtts", "Dacey (Female, English, American)"),
    ("multi_female_daniadenise_v3_uranus_bigtts", "Daphne (Female, English, American)"),
    ("multi_male_david_v3_uranus_bigtts", "David (Male, English, American)"),
    ("multi_male_audiobookjeremy_v3_uranus_bigtts", "Dean (Male, English, American)"),
    ("multi_male_ryanukaudiobook_v3_uranus_bigtts", "Declan (Male, English, British)"),
    ("multi_male_audiobook207_v3_uranus_bigtts", "Desmond (Male, English, American)"),
    ("multi_female_doris_v3_uranus_bigtts", "Doris (Female, English, American)"),
    ("multi_male_yangguangjieshuonan_v3_uranus_bigtts", "Dylan (Male, English, American)"),
    ("multi_female_pleasant-female_v3_uranus_bigtts", "Elaine (Female, English, American)"),
    ("multi_male_assistantrobertclinton_v3_uranus_bigtts", "Elliot (Male, English, American)"),
    ("multi_female_stokieukaudiobook_v3_uranus_bigtts", "Elspeth (Female, English, British)"),
    ("multi_male_fernando-martinez_v3_uranus_bigtts", "Felix (Male, English, American)"),
    ("multi_male_adjeremy_v3_uranus_bigtts", "Gavin (Male, English, American)"),
    ("multi_male_godfather_v3_uranus_bigtts", "Godfather (Male, English, American)"),
    ("multi_male_gollum_v3_uranus_bigtts", "Gollum (Male, English, American)"),
    ("multi_female_lisaamused_v3_uranus_bigtts", "Grace (Female, English, American)"),
    ("multi_male_audiobooknickpitchup_v3_uranus_bigtts", "Grant (Male, English, American)"),
    ("multi_male_michael_v3_uranus_bigtts", "Hank (Male, English, American)"),
    ("multi_female_authoritative_britishukaudiobook_v3_uranus_bigtts", "Harriet (Female, English, British)"),
    ("multi_male_evil-guy-oxley_v3_uranus_bigtts", "Harrison (Male, English, American)"),
    ("multi_female_hayley_v3_uranus_bigtts", "Hayley (Female, English, American)"),
    ("multi_female_female_tutor_ms-jenny_v3_uranus_bigtts", "Holly (Female, English, American)"),
    ("multi_female_assistantcharlottepallas_v3_uranus_bigtts", "Imogen (Female, English, American)"),
    ("multi_male_jama_v3_uranus_bigtts", "Jama (Male, English, American)"),
    ("multi_male_jamie_v3_uranus_bigtts", "Jamie (Male, English, American)"),
    ("multi_female_jane_v3_uranus_bigtts", "Jane (Female, English, American)"),
    ("multi_male_excited-male-voice_v3_uranus_bigtts", "Jasper (Male, English, American)"),
    ("multi_female_jenny_v3_uranus_bigtts", "Jenny (Female, English, American)"),
    ("multi_male_jimmy_v3_uranus_bigtts", "Jimmy (Male, English, American)"),
    ("multi_female_joanne_v3_uranus_bigtts", "Joanne (Female, English, American)"),
    ("multi_male_cowboy_john_b_v3_uranus_bigtts", "John (Male, English, American)"),
    ("multi_male_joker_v3_uranus_bigtts", "Joker (Male, English, American)"),
    ("multi_male_bill-jones_v3_uranus_bigtts", "Jones (Male, English, American)"),
    ("multi_male_josh_v3_uranus_bigtts", "Josh (Male, English, American)"),
    ("multi_male_josh_coery_v3_uranus_bigtts", "Josiah (Male, English, American)"),
    ("multi_male_diyuwenrounan_v3_uranus_bigtts", "Julian (Male, English, American)"),
    ("multi_female_kate_v3_uranus_bigtts", "Kate (Female, English, American)"),
    ("multi_female_xinwenjieshuonv_v3_uranus_bigtts", "Kayla (Female, English, American)"),
    ("multi_male_kevin_v3_uranus_bigtts", "Kevin (Male, English, American)"),
    ("multi_male_knightley_v3_uranus_bigtts", "Knightley (Male, English, British)"),
    ("multi_male_chandler_p1_v3_uranus_bigtts", "Leo (Male, English, American)"),
    ("multi_male_m208_v3_uranus_bigtts", "Levi (Male, English, American)"),
    ("multi_female_lisa_v3_uranus_bigtts", "Lisa (Female, English, American)"),
    ("multi_male_marcus_v3_uranus_bigtts", "Marcus (Male, English, American)"),
    ("multi_female_authoritative-informative_v3_uranus_bigtts", "Margaret (Female, English, American)"),
    ("multi_male_livesteve_v3_uranus_bigtts", "Mason (Male, English, American)"),
    ("multi_female_wenrouzhishijieshuonv_v3_uranus_bigtts", "Megan (Female, English, American)"),
    ("multi_female_mel_v3_uranus_bigtts", "Mel (Female, English, American)"),
    ("multi_male_michael_kevin_v3_uranus_bigtts", "Michael Kevin (Male, English, American)"),
    ("multi_male_emompho_v3_uranus_bigtts", "Mpho (Male, English, American)"),
    ("multi_female_myra_v3_uranus_bigtts", "Myra (Female, English, American)"),
    ("multi_female_emosarah_v3_uranus_bigtts", "Naomi (Female, English, American)"),
    ("multi_female_natasha_v3_uranus_bigtts", "Natasha (Female, English, American)"),
    ("multi_male_newsrobertclinton_v3_uranus_bigtts", "Nigel (Male, English, American)"),
    ("multi_female_wens_v3_uranus_bigtts", "Nora (Female, English, American)"),
    ("multi_male_deep-voice_v3_uranus_bigtts", "Orion (Male, English, American)"),
    ("multi_male_mpho_v3_uranus_bigtts", "Owen (Male, English, American)"),
    ("multi_male_audiobooknick_v3_uranus_bigtts", "Peter (Male, English, American)"),
    ("multi_female_rachel_p1_v3_uranus_bigtts", "Rachel (Female, English, American)"),
    ("multi_male_edureagan_v3_uranus_bigtts", "Reagan (Male, English, American)"),
    ("multi_male_audiobookakellostone_v3_uranus_bigtts", "Roman (Male, English, American)"),
    ("multi_male_ronald_v3_uranus_bigtts", "Ronald (Male, English, American)"),
    ("multi_male_motivational-coach_v3_uranus_bigtts", "Rory (Male, English, American)"),
    ("multi_male_adam-imitation_v3_uranus_bigtts", "Rowan (Male, English, American)"),
    ("multi_male_eduwayne_v3_uranus_bigtts", "Rupert (Male, English, American)"),
    ("multi_male_russell_v3_uranus_bigtts", "Russell (Male, English, British)"),
    ("multi_male_ryan_v3_uranus_bigtts", "Ryan (Male, English, American)"),
    ("multi_female_sarah_v3_uranus_bigtts", "Sarah (Female, English, American)"),
    ("multi_female_scarlet_p1_v3_uranus_bigtts", "Scarlet (Female, English, American)"),
    ("multi_female_livejadereese_v3_uranus_bigtts", "Selina (Female, English, American)"),
    ("multi_female_shannon_v3_uranus_bigtts", "Shannon (Female, English, American)"),
    ("multi_female_sharron_v3_uranus_bigtts", "Sharron (Female, English, American)"),
    ("multi_male_simba_p1_v3_uranus_bigtts", "Simba (Male, English, American)"),
    ("multi_male_audiobookchristo_v3_uranus_bigtts", "Simon (Male, English, American)"),
    ("multi_female_skye_v3_uranus_bigtts", "Skye (Female, English, American)"),
    ("multi_male_audiobookrobertm_v3_uranus_bigtts", "Spencer (Male, English, American)"),
    ("multi_female_stokie_v3_uranus_bigtts", "Stokie (Female, English, British)"),
    ("multi_female_myra_cmb_v3_uranus_bigtts", "Sunny (Female, English, American)"),
    ("multi_male_glen_v3_uranus_bigtts", "Theo (Male, English, American)"),
    ("multi_male_tim_v3_uranus_bigtts", "Tim (Male, English, American)"),
    ("multi_male_benukaudiobook_v3_uranus_bigtts", "Tobias (Male, English, British)"),
    ("multi_male_valentino_v3_uranus_bigtts", "Valentino (Male, English, American)"),
    ("multi_male_audiobookwayne_v3_uranus_bigtts", "Wayne (Male, English, American)"),
    ("multi_male_hen_v3_uranus_bigtts", "Wesley (Male, English, American)"),
    ("multi_female_brittney_pimintel_v3_uranus_bigtts", "Zoe (Female, English, American)"),
    ("multi_female_annika_v3_uranus_bigtts", "Annika (Female, Filipino)"),
    ("multi_male_ed_v3_uranus_bigtts", "Ed (Male, Filipino)"),
    ("multi_female_hervie_v3_uranus_bigtts", "Hervie (Female, Filipino)"),
    ("multi_female_csjeamafely_v3_uranus_bigtts", "Jeamafely (Female, Filipino)"),
    ("multi_male_jonathan_palad_v3_uranus_bigtts", "Jonathan (Male, Filipino)"),
    ("multi_male_nicolas_v3_uranus_bigtts", "Antoine (Male, French)"),
    ("multi_female_fr_f47_v3_uranus_bigtts", "Camille (Female, French)"),
    ("multi_male_newschrist_v3_uranus_bigtts", "Cedric (Male, French)"),
    ("multi_female_segolene_v3_uranus_bigtts", "Elodie (Female, French)"),
    ("multi_male_audiobookadeline_v3_uranus_bigtts", "Julien (Male, French)"),
    ("multi_male_fr_audiobookchristo_v3_uranus_bigtts", "Laurent (Male, French)"),
    ("multi_male_tris_v3_uranus_bigtts", "Mathieu (Male, French)"),
    ("multi_male_fr_m29_v3_uranus_bigtts", "Maurice (Male, French)"),
    ("multi_male_christophe_v3_uranus_bigtts", "Remi (Male, French)"),
    ("multi_female_fr_bv078_v3_uranus_bigtts", "Simone (Female, French)"),
    ("multi_male_usseau_v3_uranus_bigtts", "Usseau (Male, French)"),
    ("multi_female_eduannie_v3_uranus_bigtts", "Anke (Female, German)"),
    ("multi_female_annie_v3_uranus_bigtts", "Annie (Female, German)"),
    ("multi_female_emosammy_v3_uranus_bigtts", "Ingrid (Female, German)"),
    ("multi_female_audiobookjessica_v3_uranus_bigtts", "Jessica (Female, German)"),
    ("multi_female_audiobooksammy_v3_uranus_bigtts", "Sammy (Female, German)"),
    ("multi_female_bv081_v3_uranus_bigtts", "Stella (Female, German)"),
    ("multi_male_sven_v3_uranus_bigtts", "Sven (Male, German)"),
    ("multi_female_2001522_v3_uranus_bigtts", "Hetal (Female, Gujarati, Indian)"),
    ("multi_female_1000953_v3_uranus_bigtts", "Meera (Female, Gujarati, Indian)"),
    ("multi_male_assistantsigit_v3_uranus_bigtts", "Adi (Male, Indonesian)"),
    ("multi_male_csdimas_v3_uranus_bigtts", "Aditya (Male, Indonesian)"),
    ("multi_male_emoendryo_v3_uranus_bigtts", "Andre (Male, Indonesian)"),
    ("multi_female_csannisaartij_v3_uranus_bigtts", "Annisa (Female, Indonesian)"),
    ("multi_male_ikhwan_v3_uranus_bigtts", "Arif (Male, Indonesian)"),
    ("multi_female_yet_v3_uranus_bigtts", "Ayu (Female, Indonesian)"),
    ("multi_male_vito_v3_uranus_bigtts", "Bayu (Male, Indonesian)"),
    ("multi_female_csbellatrix_v3_uranus_bigtts", "Bella (Female, Indonesian)"),
    ("multi_male_audiobookalvinr_v3_uranus_bigtts", "Bima (Male, Indonesian)"),
    ("multi_female_newscarin_v3_uranus_bigtts", "Cahaya (Female, Indonesian)"),
    ("multi_female_bv161narration_v3_uranus_bigtts", "Celeste (Female, Indonesian)"),
    ("multi_female_cesna_v3_uranus_bigtts", "Cesna (Female, Indonesian)"),
    ("multi_female_f20_v3_uranus_bigtts", "Chloe (Female, Indonesian)"),
    ("multi_female_sita_v3_uranus_bigtts", "Citra (Female, Indonesian)"),
    ("multi_female_bv161_v3_uranus_bigtts", "Clara (Female, Indonesian)"),
    ("multi_female_bv164_v3_uranus_bigtts", "Crew (Female, Indonesian)"),
    ("multi_female_rahayu_v3_uranus_bigtts", "Dewi (Female, Indonesian)"),
    ("multi_female_csdhara_v3_uranus_bigtts", "Dhara (Female, Indonesian)"),
    ("multi_male_bv164dialogue_v3_uranus_bigtts", "Elian (Male, Indonesian)"),
    ("multi_female_audiobooketta_v3_uranus_bigtts", "Etta (Female, Indonesian)"),
    ("multi_male_audiobookazrulakmal_v3_uranus_bigtts", "Fajar (Male, Indonesian)"),
    ("multi_female_newskafidah_v3_uranus_bigtts", "Farida (Female, Indonesian)"),
    ("multi_female_csfera_v3_uranus_bigtts", "Fera (Female, Indonesian)"),
    ("multi_female_audiobookanggi_v3_uranus_bigtts", "Gita (Female, Indonesian)"),
    ("multi_male_han_v3_uranus_bigtts", "Han (Male, Indonesian)"),
    ("multi_male_audiobookdimas_v3_uranus_bigtts", "Hendra (Male, Indonesian)"),
    ("multi_female_cshindun_v3_uranus_bigtts", "Hindun (Female, Indonesian)"),
    ("multi_male_bv160narration_v3_uranus_bigtts", "Hugo (Male, Indonesian)"),
    ("multi_male_ikbal_v3_uranus_bigtts", "Ikbal (Male, Indonesian)"),
    ("multi_male_edunasrullah_v3_uranus_bigtts", "Ilham (Male, Indonesian)"),
    ("multi_female_csdewy_v3_uranus_bigtts", "Indah (Female, Indonesian)"),
    ("multi_male_bv160dialogue_v3_uranus_bigtts", "Jude (Male, Indonesian)"),
    ("multi_female_keziaoktaviana_v3_uranus_bigtts", "Kezia (Female, Indonesian)"),
    ("multi_female_audiobookdivana_v3_uranus_bigtts", "Kirana (Female, Indonesian)"),
    ("multi_male_cschris_v3_uranus_bigtts", "Krisna (Male, Indonesian)"),
    ("multi_male_m08_v3_uranus_bigtts", "Kyle (Male, Indonesian)"),
    ("multi_female_audiobookaisyah_v3_uranus_bigtts", "Lestari (Female, Indonesian)"),
    ("multi_female_emohindunlia_v3_uranus_bigtts", "Lia (Female, Indonesian)"),
    ("multi_female_csagma_v3_uranus_bigtts", "Mega (Female, Indonesian)"),
    ("multi_female_audiobooksherly_v3_uranus_bigtts", "Melati (Female, Indonesian)"),
    ("multi_female_audiobookauliya_v3_uranus_bigtts", "Nabila (Female, Indonesian)"),
    ("multi_female_cesnaft_v3_uranus_bigtts", "Nia (Female, Indonesian)"),
    ("multi_female_cesnaoc_v3_uranus_bigtts", "Oca (Female, Indonesian)"),
    ("multi_female_phulia_v3_uranus_bigtts", "Phulia (Female, Indonesian)"),
    ("multi_female_prisma_v3_uranus_bigtts", "Prisma (Female, Indonesian)"),
    ("multi_female_csputrisyahfitri_v3_uranus_bigtts", "Putri (Female, Indonesian)"),
    ("multi_female_audiobooktias_v3_uranus_bigtts", "Ratna (Female, Indonesian)"),
    ("multi_female_csrini_v3_uranus_bigtts", "Rini (Female, Indonesian)"),
    ("multi_female_csrina_v3_uranus_bigtts", "Riris (Female, Indonesian)"),
    ("multi_male_putra_v3_uranus_bigtts", "Rizky (Male, Indonesian)"),
    ("multi_male_bv160_v3_uranus_bigtts", "Rocco (Male, Indonesian)"),
    ("multi_male_bv164narration_v3_uranus_bigtts", "Ronan (Male, Indonesian)"),
    ("multi_female_csrosida_v3_uranus_bigtts", "Rosida (Female, Indonesian)"),
    ("multi_female_audiobooksabila_v3_uranus_bigtts", "Sabila (Female, Indonesian)"),
    ("multi_female_cssafina_v3_uranus_bigtts", "Safina (Female, Indonesian)"),
    ("multi_female_cscitra_v3_uranus_bigtts", "Sari (Female, Indonesian)"),
    ("multi_female_csshabrina_v3_uranus_bigtts", "Shabrina (Female, Indonesian)"),
    ("multi_female_csshindy_v3_uranus_bigtts", "Shindy (Female, Indonesian)"),
    ("multi_male_cssigit_v3_uranus_bigtts", "Sigit (Male, Indonesian)"),
    ("multi_female_audiobooksiti_v3_uranus_bigtts", "Siti (Female, Indonesian)"),
    ("multi_female_audiobooknurulhasanah_v3_uranus_bigtts", "Sri (Female, Indonesian)"),
    ("multi_female_audiobookstefanis_v3_uranus_bigtts", "Stefani (Female, Indonesian)"),
    ("multi_female_bv161dialogue_v3_uranus_bigtts", "Sylvia (Female, Indonesian)"),
    ("multi_female_cstita_v3_uranus_bigtts", "Tita (Female, Indonesian)"),
    ("multi_male_csrohman_v3_uranus_bigtts", "Umar (Male, Indonesian)"),
    ("multi_female_csvina_v3_uranus_bigtts", "Vina (Female, Indonesian)"),
    ("multi_female_csvioannisa_v3_uranus_bigtts", "Vio (Female, Indonesian)"),
    ("multi_female_audiobookwahyu_v3_uranus_bigtts", "Wahyu (Female, Indonesian)"),
    ("multi_female_triwahyuni_v3_uranus_bigtts", "Wahyuni (Female, Indonesian)"),
    ("multi_female_newsyet_v3_uranus_bigtts", "Wulan (Female, Indonesian)"),
    ("multi_male_audiobookferrysanjaya_v3_uranus_bigtts", "Yudi (Male, Indonesian)"),
    ("multi_female_newsyuli_v3_uranus_bigtts", "Yuli (Female, Indonesian)"),
    ("multi_female_csyet_v3_uranus_bigtts", "Yuni (Female, Indonesian)"),
    ("multi_female_cszozane_v3_uranus_bigtts", "Zahra (Female, Indonesian)"),
    ("multi_male_enzo_v3_uranus_bigtts", "Enzo (Male, Italian)"),
    ("multi_male_enzoaudiobook_v3_uranus_bigtts", "Lorenzo (Male, Italian)"),
    ("multi_male_luca_v3_uranus_bigtts", "Luca (Male, Italian)"),
    ("multi_male_audiobook103_v3_uranus_bigtts", "Matteo (Male, Italian)"),
    ("multi_female_freetalkjunko_v3_uranus_bigtts", "Ami (Female, Japanese)"),
    ("multi_female_bv521_v3_uranus_bigtts", "Aoi (Female, Japanese)"),
    ("multi_female_eduayum_v3_uranus_bigtts", "Ayumi (Female, Japanese)"),
    ("multi_female_bv024_v3_uranus_bigtts", "Bonnie (Female, Japanese)"),
    ("multi_female_emokeikotaga_v3_uranus_bigtts", "Chiaki (Female, Japanese)"),
    ("multi_female_assistanteriko_v3_uranus_bigtts", "Emi (Female, Japanese)"),
    ("multi_female_asmrerikoh_v3_uranus_bigtts", "Erikoh (Female, Japanese)"),
    ("multi_female_bv522_v3_uranus_bigtts", "Hana (Female, Japanese)"),
    ("multi_female_audiobookhayami_v3_uranus_bigtts", "Haruka (Female, Japanese)"),
    ("multi_female_freetalkreni_v3_uranus_bigtts", "Hinata (Female, Japanese)"),
    ("multi_male_m1_v3_uranus_bigtts", "Hiro (Male, Japanese)"),
    ("multi_male_emoyus_v3_uranus_bigtts", "Kaito (Male, Japanese)"),
    ("multi_female_emomaika_v3_uranus_bigtts", "Kanon (Female, Japanese)"),
    ("multi_female_eduerik_v3_uranus_bigtts", "Kaori (Female, Japanese)"),
    ("multi_female_adkeikotagawa_v3_uranus_bigtts", "Keikotagawa (Female, Japanese)"),
    ("multi_male_kazuki_v3_uranus_bigtts", "Keita (Male, Japanese)"),
    ("multi_male_bv524_v3_uranus_bigtts", "Ken (Male, Japanese)"),
    ("multi_male_yusukec_v3_uranus_bigtts", "Kenta (Male, Japanese)"),
    ("multi_female_bv523_v3_uranus_bigtts", "Lily (Female, Japanese)"),
    ("multi_male_maeda_v3_uranus_bigtts", "Maeda (Male, Japanese)"),
    ("multi_female_admaika_v3_uranus_bigtts", "Maika (Female, Japanese)"),
    ("multi_female_assistantmaika_v3_uranus_bigtts", "Mana (Female, Japanese)"),
    ("multi_female_edumaika_v3_uranus_bigtts", "Mayu (Female, Japanese)"),
    ("multi_female_livemaika_v3_uranus_bigtts", "Mei (Female, Japanese)"),
    ("multi_female_newsreni_v3_uranus_bigtts", "Miharu (Female, Japanese)"),
    ("multi_female_minimi_v3_uranus_bigtts", "Minimi (Female, Japanese)"),
    ("multi_female_emokokusapitchup_v3_uranus_bigtts", "Moe (Female, Japanese)"),
    ("multi_female_emokokusa_v3_uranus_bigtts", "Nana (Female, Japanese)"),
    ("multi_female_livereni_v3_uranus_bigtts", "Nanami (Female, Japanese)"),
    ("multi_male_nanase_v3_uranus_bigtts", "Nanase (Male, Japanese)"),
    ("multi_female_audiobooknanrii_v3_uranus_bigtts", "Nanri (Female, Japanese)"),
    ("multi_female_mac_v3_uranus_bigtts", "Nao (Female, Japanese)"),
    ("multi_female_edureni_v3_uranus_bigtts", "Natsuki (Female, Japanese)"),
    ("multi_male_oka_v3_uranus_bigtts", "Oka (Male, Japanese)"),
    ("multi_female_bv520_v3_uranus_bigtts", "Poppy (Female, Japanese)"),
    ("multi_female_newsmack_v3_uranus_bigtts", "Reiko (Female, Japanese)"),
    ("multi_female_emoeriko_v3_uranus_bigtts", "Rina (Female, Japanese)"),
    ("multi_male_emoryanyutarooka_v3_uranus_bigtts", "Ryota (Male, Japanese)"),
    ("multi_female_aderikoh_v3_uranus_bigtts", "Saki (Female, Japanese)"),
    ("multi_female_freetalkerikoh_v3_uranus_bigtts", "Sakura (Female, Japanese)"),
    ("multi_female_shirou_v3_uranus_bigtts", "Shirou (Female, Japanese)"),
    ("multi_male_cskaz_v3_uranus_bigtts", "Shota (Male, Japanese)"),
    ("multi_male_yusu_v3_uranus_bigtts", "Takumi (Male, Japanese)"),
    ("multi_female_liveryanyutarooka_v3_uranus_bigtts", "Tomomi (Female, Japanese)"),
    ("multi_male_emoyusuk_v3_uranus_bigtts", "Yosuke (Male, Japanese)"),
    ("multi_female_emoreni_v3_uranus_bigtts", "Yuka (Female, Japanese)"),
    ("multi_female_newserikoh_v3_uranus_bigtts", "Yuko (Female, Japanese)"),
    ("multi_male_yusuke_v3_uranus_bigtts", "Yusuke (Male, Japanese)"),
    ("multi_male_emokaz_v3_uranus_bigtts", "Yuto (Male, Japanese)"),
    ("multi_female_sona_v3_uranus_bigtts", "Eunji (Female, Korean)"),
    ("multi_female_csfemale411_v3_uranus_bigtts", "Haneul (Female, Korean)"),
    ("multi_male_sangheec_v3_uranus_bigtts", "Hyunwoo (Male, Korean)"),
    ("multi_male_kiminhwan_v3_uranus_bigtts", "In-hwan (Male, Korean)"),
    ("multi_male_sanghee_v3_uranus_bigtts", "Jaeho (Male, Korean)"),
    ("multi_male_bv545_v3_uranus_bigtts", "Jay (Male, Korean)"),
    ("multi_male_cs605_v3_uranus_bigtts", "Jinwoo (Male, Korean)"),
    ("multi_female_uje_v3_uranus_bigtts", "Jiwoo (Female, Korean)"),
    ("multi_female_kangyoo_v3_uranus_bigtts", "Kangyoo (Female, Korean)"),
    ("multi_male_kyoung_v3_uranus_bigtts", "Kyoung (Male, Korean)"),
    ("multi_female_lim_v3_uranus_bigtts", "Lim (Female, Korean)"),
    ("multi_female_audiobookmiae_v3_uranus_bigtts", "Miae (Female, Korean)"),
    ("multi_male_m03_v3_uranus_bigtts", "Minho (Male, Korean)"),
    ("multi_female_son_v3_uranus_bigtts", "Minji (Female, Korean)"),
    ("multi_female_bv546_v3_uranus_bigtts", "Momo (Female, Korean)"),
    ("multi_female_callcenteraudition_v3_uranus_bigtts", "Nari (Female, Korean)"),
    ("multi_male_audiobook503_v3_uranus_bigtts", "Seojin (Male, Korean)"),
    ("multi_male_shane_v3_uranus_bigtts", "Shane (Male, Korean)"),
    ("multi_female_soojeong_v3_uranus_bigtts", "Soyeon (Female, Korean)"),
    ("multi_female_eduling_v3_uranus_bigtts", "Yeonhee (Female, Korean)"),
    ("multi_male_csnaim_v3_uranus_bigtts", "Aiman (Male, Malay)"),
    ("multi_female_hl242964_v3_uranus_bigtts", "Aisyah (Female, Malay)"),
    ("multi_male_assistantnaim_v3_uranus_bigtts", "Amir (Male, Malay)"),
    ("multi_female_audiobookbasira_v3_uranus_bigtts", "Asira (Female, Malay)"),
    ("multi_female_hl243793_v3_uranus_bigtts", "Farah (Female, Malay)"),
    ("multi_male_ham_v3_uranus_bigtts", "Ham (Male, Malay)"),
    ("multi_male_hashim_v3_uranus_bigtts", "Hashim (Male, Malay)"),
    ("multi_male_audiobookhasrul_v3_uranus_bigtts", "Hasrul (Male, Malay)"),
    ("multi_male_hazeem_v3_uranus_bigtts", "Hazeem (Male, Malay)"),
    ("multi_male_assistantashim_v3_uranus_bigtts", "Haziq (Male, Malay)"),
    ("multi_male_amry_v3_uranus_bigtts", "Imran (Male, Malay)"),
    ("multi_female_hl243228_v3_uranus_bigtts", "Izzah (Female, Malay)"),
    ("multi_female_feiyiban_female501_malay_cellcente_v3_uranus_bigtts", "Malay (Female, Malay)"),
    ("multi_female_liveqiselias_v3_uranus_bigtts", "Nadia (Female, Malay)"),
    ("multi_male_naim_v3_uranus_bigtts", "Naim (Male, Malay)"),
    ("multi_female_hl243650_v3_uranus_bigtts", "Nurul (Female, Malay)"),
    ("multi_female_qis_v3_uranus_bigtts", "Qis (Female, Malay)"),
    ("multi_female_audiobookshiilla_v3_uranus_bigtts", "Shiilla (Female, Malay)"),
    ("multi_female_cssuraya_v3_uranus_bigtts", "Suraya (Female, Malay)"),
    ("multi_male_livenaim_v3_uranus_bigtts", "Syafiq (Male, Malay)"),
    ("multi_female_audiobooksharon_v3_uranus_bigtts", "Syahira (Female, Malay)"),
    ("multi_female_newsqiselias_v3_uranus_bigtts", "Wani (Female, Malay)"),
    ("multi_female_2002190_v3_uranus_bigtts", "Aditi (Female, Marathi, Indian)"),
    ("multi_female_ana_v3_uranus_bigtts", "Ana (Female, Portuguese, Brazilian)"),
    ("multi_male_bv531_v3_uranus_bigtts", "Arthur (Male, Portuguese, Brazilian)"),
    ("multi_female_mich_v3_uranus_bigtts", "Bruna (Female, Portuguese)"),
    ("multi_female_maria_v3_uranus_bigtts", "Camila (Female, Portuguese, Brazilian)"),
    ("multi_female_bv173_v3_uranus_bigtts", "Diana (Female, Portuguese, Brazilian)"),
    ("multi_female_bv173dialogue_v3_uranus_bigtts", "Elena (Female, Portuguese, Brazilian)"),
    ("multi_female_bv173narrator_v3_uranus_bigtts", "Emma (Female, Portuguese, Brazilian)"),
    ("multi_female_bv173emotion_v3_uranus_bigtts", "Lola (Female, Portuguese, Brazilian)"),
    ("multi_female_mari_v3_uranus_bigtts", "Mari (Female, Portuguese, Brazilian)"),
    ("multi_male_bv172narrator_v3_uranus_bigtts", "Miles (Male, Portuguese, Brazilian)"),
    ("multi_male_rael_v3_uranus_bigtts", "Rael (Male, Portuguese, Brazilian)"),
    ("multi_male_eduardo-s_v3_uranus_bigtts", "Rafael (Male, Portuguese)"),
    ("multi_male_bv172_v3_uranus_bigtts", "Sam (Male, Portuguese, Brazilian)"),
    ("multi_female_bv530_v3_uranus_bigtts", "Sofia (Female, Portuguese, Brazilian)"),
    ("multi_male_audiobookbrazilianportuguesemalevoice_v3_uranus_bigtts", "Thiago (Male, Portuguese)"),
    ("multi_male_martins_v3_uranus_bigtts", "Toby (Male, Portuguese, Brazilian)"),
    ("multi_male_bv172emotion_v3_uranus_bigtts", "Vincent (Male, Portuguese, Brazilian)"),
    ("multi_male_bv172dialogue_v3_uranus_bigtts", "Walter (Male, Portuguese, Brazilian)"),
    ("multi_female_cs902_v3_uranus_bigtts", "Alina (Female, Russian)"),
    ("multi_female_af07_v3_uranus_bigtts", "Amelia (Female, Russian)"),
    ("multi_male_audiobookmale602_v3_uranus_bigtts", "Anton (Male, Russian)"),
    ("multi_male_ben_v3_uranus_bigtts", "Ben (Male, Russian)"),
    ("multi_male_m11_v3_uranus_bigtts", "Dmitri (Male, Russian)"),
    ("multi_male_newstamer_v3_uranus_bigtts", "Grigori (Male, Russian)"),
    ("multi_female_csirina_v3_uranus_bigtts", "Irina (Female, Russian)"),
    ("multi_female_irinae_v3_uranus_bigtts", "Irinae (Female, Russian)"),
    ("multi_female_sophie_v3_uranus_bigtts", "Ksenia (Female, Russian)"),
    ("multi_female_audiobookolen_v3_uranus_bigtts", "Oksana (Female, Russian)"),
    ("multi_male_pavel_v3_uranus_bigtts", "Pavel (Male, Russian)"),
    ("multi_male_vlad_v3_uranus_bigtts", "Silas (Male, Russian)"),
    ("multi_female_liveolena_v3_uranus_bigtts", "Svetlana (Female, Russian)"),
    ("multi_male_cstamer_v3_uranus_bigtts", "Tamer (Male, Russian)"),
    ("multi_male_vadim_v3_uranus_bigtts", "Vadim (Male, Russian)"),
    ("multi_female_emoserafima_v3_uranus_bigtts", "Vera (Female, Russian)"),
    ("multi_male_audiobooktamerl_v3_uranus_bigtts", "Yuri (Male, Russian)"),
    ("multi_male_salvador_v3_uranus_bigtts", "Alvaro (Male, Spanish, Spain)"),
    ("multi_male_audiobooksalvad_v3_uranus_bigtts", "Andres (Male, Spanish, Spain)"),
    ("multi_male_angel_v3_uranus_bigtts", "Angel (Male, Spanish, Spain)"),
    ("multi_female_es_edunoemiprado_v3_uranus_bigtts", "Beatriz (Female, Spanish, Spain)"),
    ("multi_female_assistantkalacarela_v3_uranus_bigtts", "Carmen (Female, Spanish, Spain)"),
    ("multi_male_cs37_v3_uranus_bigtts", "Cesar (Male, Spanish, Mexican)"),
    ("multi_female_cstania_v3_uranus_bigtts", "Cstania (Female, Spanish, Mexican)"),
    ("multi_male_dani_v3_uranus_bigtts", "Dani (Male, Spanish, Spain)"),
    ("multi_male_ht_mx_m012_v3_uranus_bigtts", "Derek (Male, Spanish, Mexican)"),
    ("multi_male_bv165dialogue_v3_uranus_bigtts", "Diego (Male, Spanish, Mexican)"),
    ("multi_male_audiobookfranciscoalfaro_v3_uranus_bigtts", "Emilio (Male, Spanish, Spain)"),
    ("multi_male_felipe_v3_uranus_bigtts", "Felipe (Male, Spanish, Mexican)"),
    ("multi_male_francisc_v3_uranus_bigtts", "Francisc (Male, Spanish, Spain)"),
    ("multi_female_bv166narrator_v3_uranus_bigtts", "Freya (Female, Spanish, Mexican)"),
    ("multi_male_audiobookangel_v3_uranus_bigtts", "Gabriel (Male, Spanish, Spain)"),
    ("multi_female_gomez_v3_uranus_bigtts", "Gomez (Female, Spanish, Mexican)"),
    ("multi_female_bv084_v3_uranus_bigtts", "Gracie (Female, Spanish, Spain)"),
    ("multi_male_guillem_v3_uranus_bigtts", "Guillem (Male, Spanish, Spain)"),
    ("multi_male_csmale301_v3_uranus_bigtts", "Gustavo (Male, Spanish, Mexican)"),
    ("multi_male_narrationsalvad_v3_uranus_bigtts", "Ignacio (Male, Spanish, Spain)"),
    ("multi_female_bv065_v3_uranus_bigtts", "Irene (Female, Spanish, Mexican)"),
    ("multi_female_educationalinstitution4_v3_uranus_bigtts", "Itzel (Female, Spanish, Mexican)"),
    ("multi_male_adjuancar_v3_uranus_bigtts", "Javier (Male, Spanish, Spain)"),
    ("multi_male_cs1264_v3_uranus_bigtts", "Joaquin (Male, Spanish, Mexican)"),
    ("multi_female_audiobookkaren_v3_uranus_bigtts", "Karen (Female, Spanish, Mexican)"),
    ("multi_female_audiobookkimberly_v3_uranus_bigtts", "Kimberly (Female, Spanish, Mexican)"),
    ("multi_male_leon_v3_uranus_bigtts", "Leon (Male, Spanish, Mexican)"),
    ("multi_female_leslie_v3_uranus_bigtts", "Leslie (Female, Spanish, Mexican)"),
    ("multi_female_monica_v3_uranus_bigtts", "Lucia (Female, Spanish, Spain)"),
    ("multi_female_bv166dialogue_v3_uranus_bigtts", "Lucy (Female, Spanish, Mexican)"),
    ("multi_female_2000179_v3_uranus_bigtts", "Malena (Female, Spanish, Argentinian)"),
    ("multi_male_marcelo_v3_uranus_bigtts", "Marcelo (Male, Spanish, Mexican)"),
    ("multi_male_bv165narrator_v3_uranus_bigtts", "Marcos (Male, Spanish, Mexican)"),
    ("multi_female_assistantnoemiprado_v3_uranus_bigtts", "Mariana (Female, Spanish, Mexican)"),
    ("multi_male_mariano_v3_uranus_bigtts", "Mariano (Male, Spanish, Spain)"),
    ("multi_female_ht_mx_f6_v3_uranus_bigtts", "Marisol (Female, Spanish, Spain)"),
    ("multi_female_audiobookmary_v3_uranus_bigtts", "Mary (Female, Spanish, Mexican)"),
    ("multi_male_adange_v3_uranus_bigtts", "Mateo (Male, Spanish, Spain)"),
    ("multi_male_migu_v3_uranus_bigtts", "Migu (Male, Spanish, Mexican)"),
    ("multi_female_audiobooknancy_v3_uranus_bigtts", "Nancy (Female, Spanish, Mexican)"),
    ("multi_male_osch_v3_uranus_bigtts", "Nico (Male, Spanish, Spain)"),
    ("multi_male_freetalkfrancis_v3_uranus_bigtts", "Pablo (Male, Spanish, Spain)"),
    ("multi_female_assistantmonica_v3_uranus_bigtts", "Paula (Female, Spanish, Spain)"),
    ("multi_female_livenoemiprado_v3_uranus_bigtts", "Pilar (Female, Spanish, Spain)"),
    ("multi_male_adsalvad_v3_uranus_bigtts", "Rafa (Male, Spanish, Spain)"),
    ("multi_female_audiobooktania_v3_uranus_bigtts", "Renata (Female, Spanish, Mexican)"),
    ("multi_female_audiobookkalacarela_v3_uranus_bigtts", "Rocio (Female, Spanish, Spain)"),
    ("multi_female_romina_v3_uranus_bigtts", "Romina (Female, Spanish, Spain)"),
    ("multi_female_bv166emotion_v3_uranus_bigtts", "Rosa (Female, Spanish, Mexican)"),
    ("multi_female_edunoemiprado_v3_uranus_bigtts", "Rosario (Female, Spanish, Mexican)"),
    ("multi_male_audiobooksamuel_v3_uranus_bigtts", "Samuel (Male, Spanish, Mexican)"),
    ("multi_male_cssalvad_v3_uranus_bigtts", "Tomas (Male, Spanish, Spain)"),
    ("multi_female_3012214_v3_uranus_bigtts", "Amani (Female, Swahili, Kenyan)"),
    ("multi_female_1000733_v3_uranus_bigtts", "Neema (Female, Swahili, Kenyan)"),
    ("multi_female_1000137_v3_uranus_bigtts", "Zawadi (Female, Swahili, Kenyan)"),
    ("multi_female_2003758_v3_uranus_bigtts", "Zuri (Female, Swahili, Kenyan)"),
    ("multi_female_2001057_v3_uranus_bigtts", "Ananya (Female, Telugu, Indian)"),
    ("multi_female_1000233_v3_uranus_bigtts", "Kiran (Female, Telugu, Indian)"),
    ("multi_male_angpao_v3_uranus_bigtts", "Angpao (Male, Thai)"),
    ("multi_female_cake_v3_uranus_bigtts", "Cake (Female, Thai)"),
    ("multi_male_thanakorn_v3_uranus_bigtts", "Chatri (Male, Thai)"),
    ("multi_female_csbusaba_v3_uranus_bigtts", "Csbusaba (Female, Thai)"),
    ("multi_female_audiobookpraew_v3_uranus_bigtts", "Duang (Female, Thai)"),
    ("multi_female_elle_v3_uranus_bigtts", "Elle (Female, Thai)"),
    ("multi_female_bv568_fear_v3_uranus_bigtts", "Iris (Female, Thai)"),
    ("multi_female_audiobookchannap_v3_uranus_bigtts", "Kanya (Female, Thai)"),
    ("multi_female_bv568_sad_v3_uranus_bigtts", "Lydia (Female, Thai)"),
    ("multi_female_bv568_neutral_v3_uranus_bigtts", "Mildred (Female, Thai)"),
    ("multi_female_misa_v3_uranus_bigtts", "Misa (Female, Thai)"),
    ("multi_male_natcha_v3_uranus_bigtts", "Natcha (Male, Thai)"),
    ("multi_male_nopparat_v3_uranus_bigtts", "Nopparat (Male, Thai)"),
    ("multi_male_paran_v3_uranus_bigtts", "Paran (Male, Thai)"),
    ("multi_female_bv568_suprise_v3_uranus_bigtts", "Phoebe (Female, Thai)"),
    ("multi_female_assistantchannap_v3_uranus_bigtts", "Pim (Female, Thai)"),
    ("multi_female_tess_v3_uranus_bigtts", "Tess (Female, Thai)"),
    ("multi_female_bv568_hate_v3_uranus_bigtts", "Valentina (Female, Thai)"),
    ("multi_female_bv568_angry_v3_uranus_bigtts", "Valeria (Female, Thai)"),
    ("multi_female_bv568_happy_v3_uranus_bigtts", "Zara (Female, Thai)"),
    ("multi_male_yilmaz_v3_uranus_bigtts", "Yilmaz (Male, Turkish)"),
    ("multi_female_2002083_v3_uranus_bigtts", "Sana (Female, Urdu, Pakistani)"),
    ("multi_male_san_v3_uranus_bigtts", "Duc (Male, Vietnamese)"),
    ("multi_female_hong_v3_uranus_bigtts", "Hong (Female, Vietnamese)"),
    ("multi_male_m018-10b_v3_uranus_bigtts", "Huy (Male, Vietnamese)"),
    ("multi_male_khanh_v3_uranus_bigtts", "Khanh (Male, Vietnamese)"),
    ("multi_male_ducdung_v3_uranus_bigtts", "Khoa (Male, Vietnamese)"),
    ("multi_female_ling_v3_uranus_bigtts", "Ling (Female, Vietnamese)"),
    ("multi_female_linh_v3_uranus_bigtts", "Linh (Female, Vietnamese)"),
    ("multi_female_annie-hue-phung_v3_uranus_bigtts", "Ngoc (Female, Vietnamese)"),
    ("multi_female_partner_v3_uranus_bigtts", "Partner (Female, Vietnamese)"),
    ("multi_male_phuong_v3_uranus_bigtts", "Phuong (Male, Vietnamese)"),
    ("multi_female_ruan_v3_uranus_bigtts", "Ruan (Female, Vietnamese)"),
    ("multi_female_f015-07b_v3_uranus_bigtts", "Trang (Female, Vietnamese)"),
    ("multi_female_wu_v3_uranus_bigtts", "Wu (Female, Vietnamese)"),
    ("multi_male_wumg_v3_uranus_bigtts", "Wumg (Male, Vietnamese)"),
]

SEED_TTS_3_LANGUAGES: dict[str, str] = {
    "auto": "auto",
    "Afrikaans": "af",
    "Albanian": "sq",
    "Amharic": "am",
    "Arabic": "ar",
    "Armenian": "hy",
    "Assamese": "as",
    "Asturian": "ast",
    "Azerbaijani": "az",
    "Belarusian": "be",
    "Bengali": "bn",
    "Bosnian": "bs",
    "Bulgarian": "bg",
    "Burmese": "my",
    "Cantonese": "yue",
    "Catalan": "ca",
    "Cebuano": "ceb",
    "Chichewa": "ny",
    "Chinese": "zh",
    "Chinese (Beijing dialect)": "zh-CN-x-beijing",
    "Chinese (Changsha dialect)": "zh-CN-x-changsha",
    "Chinese (Hakka)": "zh-CN-x-kejia",
    "Chinese (Henan dialect)": "zh-CN-x-henan",
    "Chinese (Hubei dialect)": "zh-CN-x-hubei",
    "Chinese (Min Nan)": "zh-CN-x-minnan",
    "Chinese (Nanchang dialect)": "zh-CN-x-nanchang",
    "Chinese (Nanjing dialect)": "zh-CN-x-nanjing",
    "Chinese (Northeastern dialect)": "zh-CN-x-dongbei",
    "Chinese (Shaanxi dialect)": "zh-CN-x-shaanxi",
    "Chinese (Shandong dialect)": "zh-CN-x-shandong",
    "Chinese (Shanghainese)": "zh-CN-x-shanghai",
    "Chinese (Sichuan dialect)": "zh-CN-x-sichuan",
    "Chinese (Taiwan accent)": "zh-CN-x-taiwan",
    "Chinese (Tangshan dialect)": "zh-CN-x-tangshan",
    "Chinese (Tianjin dialect)": "zh-CN-x-tianjin",
    "Croatian": "hr",
    "Czech": "cs",
    "Danish": "da",
    "Dutch": "nl",
    "English": "en",
    "English (United Kingdom)": "en-GB",
    "Estonian": "et",
    "Filipino": "fil",
    "Finnish": "fi",
    "French": "fr",
    "Galician": "gl",
    "Georgian": "ka",
    "German": "de",
    "Greek": "el",
    "Gujarati": "gu",
    "Hausa": "ha",
    "Hebrew": "he",
    "Hindi": "hi",
    "Hungarian": "hu",
    "Icelandic": "is",
    "Igbo": "ig",
    "Indonesian": "id",
    "Italian": "it",
    "Japanese": "ja",
    "Javanese": "jv",
    "Kabuverdianu": "kea",
    "Kamba": "kam",
    "Kannada": "kn",
    "Kazakh": "kk",
    "Khmer": "km",
    "Korean": "ko",
    "Kyrgyz": "ky",
    "Lao": "lo",
    "Latvian": "lv",
    "Lingala": "ln",
    "Lithuanian": "lt",
    "Luganda": "lg",
    "Luo": "luo",
    "Luxembourgish": "lb",
    "Macedonian": "mk",
    "Malay": "ms",
    "Malayalam": "ml",
    "Maltese": "mt",
    "Marathi": "mr",
    "Mongolian": "mn",
    "Māori": "mi",
    "Nepali": "ne",
    "Nigerian Fulfulde": "fuv",
    "Norwegian": "no",
    "Occitan": "oc",
    "Oriya": "ory",
    "Pashto": "ps",
    "Persian": "fa",
    "Polish": "pl",
    "Portuguese": "pt",
    "Portuguese (Brazil)": "pt-BR",
    "Punjabi": "pa",
    "Romanian": "ro",
    "Russian": "ru",
    "Sepedi": "nso",
    "Serbian": "sr",
    "Shona": "sn",
    "Sindhi": "sd",
    "Slovak": "sk",
    "Slovenian": "sl",
    "Sorani Kurdish": "ckb",
    "Spanish": "es",
    "Spanish (Mexico)": "es-MX",
    "Swahili": "sw",
    "Swedish": "sv",
    "Tajik": "tg",
    "Tamil": "ta",
    "Telugu": "te",
    "Thai": "th",
    "Turkish": "tr",
    "Ukrainian": "uk",
    "Umbundu": "umb",
    "Urdu": "ur",
    "Uzbek": "uz",
    "Vietnamese": "vi",
    "Welsh": "cy",
    "Wolof": "wo",
    "Xhosa": "xh",
    "Yoruba": "yo",
    "Zulu": "zu",
}

SEED_TTS_3_SUBTITLE_LANGUAGES = {
    "auto", "ar", "az", "bg", "bn", "cs", "da", "de", "el", "en", "en-GB", "es", "es-MX", "fi", "fil", "fr", "hu",
    "id", "it", "ja", "kk", "km", "ko", "ms", "my", "nl", "no", "pa", "pl", "pt", "pt-BR", "ro", "ru", "sv", "sw",
    "th", "tr", "uk", "ur", "vi", "yue", "zh", "zh-CN-x-beijing", "zh-CN-x-changsha", "zh-CN-x-dongbei",
    "zh-CN-x-henan", "zh-CN-x-hubei", "zh-CN-x-kejia", "zh-CN-x-minnan", "zh-CN-x-nanchang", "zh-CN-x-nanjing",
    "zh-CN-x-shaanxi", "zh-CN-x-shandong", "zh-CN-x-shanghai", "zh-CN-x-sichuan", "zh-CN-x-taiwan",
    "zh-CN-x-tangshan", "zh-CN-x-tianjin",
}
