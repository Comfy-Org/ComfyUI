"""
API Nodes for Gemini Multimodal LLM Usage via Remote API
See: https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference
"""

import asyncio
import base64
import math
import os
import re
from fnmatch import fnmatch
from io import BytesIO
from typing import Any, Literal
from urllib.parse import urlparse

import torch
from PIL import Image
from typing_extensions import override

import folder_paths
from comfy.utils import common_upscale
from comfy_api.latest import IO, ComfyExtension, Input, InputImpl, Types
from comfy_api_nodes.apis.gemini import (
    GeminiContent,
    GeminiDecisionAnswer,
    GeminiDecisionChoiceQuestion,
    GeminiDecisionNoulQuestion,
    GeminiDecisionRequest,
    GeminiDecisionResponse,
    GeminiDecisionScoreQuestion,
    GeminiFile,
    GeminiFileData,
    GeminiGenerateContentRequest,
    GeminiGenerationConfig,
    GeminiGenerateContentResponse,
    GeminiImageConfig,
    GeminiImageGenerateContentRequest,
    GeminiImageGenerationConfig,
    GeminiImageMetadata,
    GeminiImageOutputOptions,
    GeminiInlineData,
    GeminiInteraction,
    GeminiInteractionGenerationConfig,
    GeminiInteractionMediaPart,
    GeminiInteractionRequest,
    GeminiInteractionResponseFormat,
    GeminiInteractionTextPart,
    GeminiInteractionVideoConfig,
    GeminiMediaResolution,
    GeminiMimeType,
    GeminiMultiSpeakerVoiceConfig,
    GeminiPart,
    GeminiRole,
    GeminiSpeakerVoiceConfig,
    GeminiSpeechConfig,
    GeminiSpeechContent,
    GeminiSpeechGenerationConfig,
    GeminiSpeechMetadata,
    GeminiSpeechPart,
    GeminiSpeechRequest,
    GeminiSystemInstructionContent,
    GeminiTextPart,
    GeminiThinkingConfig,
    GeminiVoiceConfig,
)
from comfy_api_nodes.apis.gemini_voices import GEMINI_TTS_VOICES
from comfy_api_nodes.util import (
    ApiEndpoint,
    audio_bytes_to_audio_input,
    audio_to_base64_string,
    bytesio_to_image_tensor,
    convert_mask_to_image,
    download_url_to_bytesio,
    download_url_to_image_tensor,
    download_url_to_video_output,
    downscale_image_tensor,
    get_number_of_images,
    pad_images_to_common_channels,
    pil_to_bytesio,
    poll_op,
    resize_mask_to_image,
    router_op,
    sync_op,
    sync_op_raw,
    tensor_to_base64_string,
    tensor_to_bytesio,
    tensor_to_pil,
    upload_audio_to_comfyapi,
    upload_file_to_comfyapi,
    upload_image_to_comfyapi,
    upload_images_to_comfyapi,
    upload_video_to_comfyapi,
    validate_string,
    validate_video_duration,
    video_to_base64_string,
)
from comfy_api_nodes.util.svg_layering import embed_fonts, embed_matched_layers, image_references
from comfy_extras.nodes_images import SVG
from server import PromptServer

GEMINI_BASE_ENDPOINT = "/proxy/vertexai/gemini"
GEMINI_FILE_URI_MAX_BYTES = 15 * 1024 * 1024
GEMINI_INTERACTIONS_ENDPOINT = "/proxy/gemini-interactions"
GEMINI_DECISIONS_ENDPOINT = "/proxy/gemini-decisions"
GEMINI_MAX_INPUT_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
GEMINI_URL_INPUT_BUDGET = 10
GEMINI_MAX_INLINE_BYTES = 18 * 1024 * 1024
GEMINI_INTERACTIONS_MAX_INLINE_BYTES = 90 * 1024 * 1024  # the Interactions API rejects requests over ~100MiB
GEMINI_IMAGE_SYS_PROMPT = (
    "You are an expert image-generation engine. You must ALWAYS produce an image.\n"
    "Interpret all user input—regardless of "
    "format, intent, or abstraction—as literal visual directives for image composition.\n"
    "If a prompt is conversational or lacks specific visual details, "
    "you must creatively invent a concrete visual scenario that depicts the concept.\n"
    "Prioritize generating the visual representation above any text, formatting, or conversational requests."
)

GEMINI_IMAGE_2_PRICE_BADGE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["model", "resolution"]),
    expr="""
    (
      $m := widgets.model;
      $r := widgets.resolution;
      $isFlash := $contains($m, "nano banana 2");
      $flashPrices := {"1k": 0.0835, "2k": 0.1217, "4k": 0.1848};
      $proPrices := {"1k": 0.1608, "2k": 0.1608, "4k": 0.288};
      $prices := $isFlash ? $flashPrices : $proPrices;
      {"type":"usd","usd": $lookup($prices, $r), "format":{"suffix":"/Image","approximate":true}}
    )
    """,
)


async def create_image_parts(
    cls: type[IO.ComfyNode],
    images: Input.Image | list[Input.Image],
    image_limit: int = 0,
) -> list[GeminiPart]:
    image_parts: list[GeminiPart] = []
    if image_limit < 0:
        raise ValueError("image_limit must be greater than or equal to 0 when creating Gemini image parts.")

    # Accept either a single (possibly-batched) tensor or a list of them; share URL budget across all.
    images_list: list[Input.Image] = images if isinstance(images, list) else [images]
    total_images = sum(get_number_of_images(img) for img in images_list)
    if total_images <= 0:
        raise ValueError("No images provided to create_image_parts; at least one image is required.")

    # If image_limit == 0 --> use all images; otherwise clamp to image_limit.
    effective_max = total_images if image_limit == 0 else min(total_images, image_limit)

    # Number of images we'll send as URLs (fileData)
    num_url_images = min(effective_max, 10)  # Vertex API max number of image links
    upload_kwargs: dict = {"wait_label": "Uploading reference images"}
    if effective_max > num_url_images:
        # Split path (e.g. 11+ images): suppress per-image counter to avoid a confusing dual-fraction label.
        upload_kwargs = {
            "wait_label": f"Uploading reference images ({num_url_images}+)",
            "show_batch_index": False,
        }
    reference_images_urls = await upload_images_to_comfyapi(
        cls,
        images_list,
        max_images=num_url_images,
        **upload_kwargs,
    )
    for reference_image_url in reference_images_urls:
        image_parts.append(
            GeminiPart(
                fileData=GeminiFileData(
                    mimeType=GeminiMimeType.image_png,
                    fileUri=reference_image_url,
                )
            )
        )
    if effective_max > num_url_images:
        flat: list[torch.Tensor] = []
        for tensor in images_list:
            if len(tensor.shape) == 4:
                flat.extend(tensor[i] for i in range(tensor.shape[0]))
            else:
                flat.append(tensor)
        for idx in range(num_url_images, effective_max):
            image_parts.append(
                GeminiPart(
                    inlineData=GeminiInlineData(
                        mimeType=GeminiMimeType.image_png,
                        data=tensor_to_base64_string(flat[idx]),
                    )
                )
            )
    return image_parts


def _mime_matches(mime: GeminiMimeType | None, pattern: str) -> bool:
    """Check if a MIME type matches a pattern. Supports fnmatch globs (e.g. 'image/*')."""
    if mime is None:
        return False
    return fnmatch(mime.value, pattern)


def get_parts_by_type(response: GeminiGenerateContentResponse, part_type: Literal["text"] | str) -> list[GeminiPart]:
    """
    Filter response parts by their type.

    Args:
        response: The API response from Gemini.
        part_type: Type of parts to extract ("text" or a MIME type).

    Returns:
        List of response parts matching the requested type.
    """
    if not response.candidates:
        if response.promptFeedback and response.promptFeedback.blockReason:
            feedback = response.promptFeedback
            raise ValueError(
                f"Gemini API blocked the request. Reason: {feedback.blockReason} ({feedback.blockReasonMessage})"
            )
        raise ValueError(
            "Gemini API returned no response candidates. If you are using the `IMAGE` modality, "
            "try changing it to `IMAGE+TEXT` to view the model's reasoning and understand why image generation failed."
        )
    parts = []
    blocked_reasons = []
    for candidate in response.candidates:
        if candidate.finishReason and candidate.finishReason.upper() == "IMAGE_PROHIBITED_CONTENT":
            blocked_reasons.append(candidate.finishMessage or candidate.finishReason)
            continue
        if candidate.content is None or candidate.content.parts is None:
            continue
        for part in candidate.content.parts:
            if part_type == "text" and part.text:
                parts.append(part)
            elif part.inlineData and _mime_matches(part.inlineData.mimeType, part_type):
                parts.append(part)
            elif part.fileData and _mime_matches(part.fileData.mimeType, part_type):
                parts.append(part)

    if not parts and blocked_reasons:
        raise ValueError(f"Gemini API blocked the request: {'; '.join(blocked_reasons)}")

    return parts


def get_text_from_response(response: GeminiGenerateContentResponse) -> str:
    """
    Extract and concatenate all text parts from the response.

    Args:
        response: The API response from Gemini.

    Returns:
        Combined text from all text parts in the response.
    """
    parts = get_parts_by_type(response, "text")
    return "\n".join([part.text for part in parts])


async def get_images_from_response(response: GeminiGenerateContentResponse, thought: bool) -> list[Input.Image]:
    image_tensors: list[Input.Image] = []
    parts = get_parts_by_type(response, "image/*")
    for part in parts:
        if (part.thought is True) != thought:
            continue
        if part.inlineData:
            image_data = base64.b64decode(part.inlineData.data)
            returned_image = bytesio_to_image_tensor(BytesIO(image_data))
        else:
            returned_image = await download_url_to_image_tensor(part.fileData.fileUri)
        image_tensors.append(returned_image)
    if not image_tensors and not thought:
        # No images generated --> extract text response for a meaningful error
        model_message = get_text_from_response(response).strip()
        if model_message:
            raise ValueError(f"Gemini did not generate an image. Model response: {model_message}")
        raise ValueError(
            "Gemini did not generate an image. "
            "Try rephrasing your prompt or changing the response modality to 'IMAGE+TEXT' "
            "to see the model's reasoning."
        )
    return image_tensors


async def get_image_from_response(response: GeminiGenerateContentResponse, thought: bool = False) -> Input.Image:
    image_tensors = await get_images_from_response(response, thought)
    if not image_tensors:
        return torch.zeros((1, 1024, 1024, 3))
    return torch.cat(pad_images_to_common_channels(image_tensors), dim=0)


def get_text_from_interaction(interaction: GeminiInteraction) -> str:
    """Extract and concatenate all model output text from an Interactions API response."""
    texts = []
    for step in interaction.steps or []:
        if step.type != "model_output":
            continue
        for content in step.content or []:
            if content.type == "text" and content.text:
                texts.append(content.text)
    return "\n".join(texts)


async def get_video_from_interaction(
    interaction: GeminiInteraction, cls: type[IO.ComfyNode] | None = None
) -> InputImpl.VideoFromFile:
    for step in interaction.steps or []:
        if step.type != "model_output":
            continue
        for content in step.content or []:
            if content.type != "video":
                continue
            if content.data:
                return InputImpl.VideoFromFile(BytesIO(base64.b64decode(content.data)))
            if content.uri:
                return await download_interaction_video(content.uri, cls=cls)
    model_message = get_text_from_interaction(interaction).strip()
    if model_message:
        raise ValueError(f"Gemini did not generate a video. Model response: {model_message}")
    raise ValueError(
        "Gemini did not generate a video. Try rephrasing your prompt, "
        "shortening the requested duration, or reducing the number of input images/videos."
    )


GEMINI_FILES_HOST = "generativelanguage.googleapis.com"


async def download_interaction_video(uri: str, cls: type[IO.ComfyNode] | None = None) -> InputImpl.VideoFromFile:
    parsed = urlparse(uri)
    if parsed.netloc != GEMINI_FILES_HOST or "/files/" not in parsed.path:
        return await download_url_to_video_output(uri, cls=cls)
    name = uri.split("?", 1)[0].rsplit("/files/", 1)[-1].split(":", 1)[0]
    await poll_op(
        cls,
        ApiEndpoint(path=f"{GEMINI_INTERACTIONS_ENDPOINT}/files/{name}", query_params={"fields": "state"}),
        response_model=GeminiFile,
        status_extractor=lambda file: file.state,
        # Google may mark a finished output FAILED; its video still downloads
        completed_statuses=["ACTIVE", "FAILED"],
        failed_statuses=[],
        queued_statuses=["PROCESSING"],
        poll_interval=3.0,
        max_poll_attempts=200,
    )
    video_bytes = await sync_op_raw(
        cls,
        ApiEndpoint(path=f"{GEMINI_INTERACTIONS_ENDPOINT}/files/{name}:download", query_params={"alt": "media"}),
        as_binary=True,
        wait_label="Downloading video",
    )
    return InputImpl.VideoFromFile(BytesIO(video_bytes))


def create_video_parts(video_input: Input.Video) -> list[GeminiPart]:
    """Convert a single video input to Gemini API compatible parts (inline MP4/H.264)."""
    base_64_string = video_to_base64_string(
        video_input, container_format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264
    )
    return [
        GeminiPart(
            inlineData=GeminiInlineData(
                mimeType=GeminiMimeType.video_mp4,
                data=base_64_string,
            )
        )
    ]


def create_audio_parts(audio_input: Input.Audio) -> list[GeminiPart]:
    """Convert an audio input to Gemini API compatible parts (one inline MP3 part per batch item)."""
    audio_parts: list[GeminiPart] = []
    for batch_index in range(audio_input["waveform"].shape[0]):
        # Recreate an IO.AUDIO object for the given batch dimension index
        audio_at_index = Input.Audio(
            waveform=audio_input["waveform"][batch_index].unsqueeze(0),
            sample_rate=audio_input["sample_rate"],
        )
        # Convert to MP3 format for compatibility with Gemini API
        audio_bytes = audio_to_base64_string(
            audio_at_index,
            container_format="mp3",
            codec_name="libmp3lame",
        )
        audio_parts.append(
            GeminiPart(
                inlineData=GeminiInlineData(
                    mimeType=GeminiMimeType.audio_mp3,
                    data=audio_bytes,
                )
            )
        )
    return audio_parts


def _flatten_images(images: list[Input.Image]) -> list[torch.Tensor]:
    """Expand any batched image tensors into individual (H, W, C) frames, preserving order."""
    frames: list[torch.Tensor] = []
    for img in images:
        if len(img.shape) == 4:
            frames.extend(img[i] for i in range(img.shape[0]))
        else:
            frames.append(img)
    return frames


def _flatten_audio(audios: list[Input.Audio]) -> list[Input.Audio]:
    """Expand any batched audio inputs into individual single-clip audio inputs, preserving order."""
    clips: list[Input.Audio] = []
    for audio in audios:
        waveform = audio["waveform"]
        for i in range(waveform.shape[0]):
            clips.append(Input.Audio(waveform=waveform[i].unsqueeze(0), sample_rate=audio["sample_rate"]))
    return clips


async def _media_url_part(cls: type[IO.ComfyNode], kind: str, payload: Any) -> GeminiPart:
    """Upload a single media unit to ComfyAPI storage and return a fileData (URL) part."""
    if kind == "image":
        url = await upload_image_to_comfyapi(cls, payload, mime_type="image/png", wait_label="Uploading image")
        return GeminiPart(fileData=GeminiFileData(mimeType=GeminiMimeType.image_png, fileUri=url))
    if kind == "audio":
        url = await upload_audio_to_comfyapi(
            cls, payload, container_format="mp3", codec_name="libmp3lame", mime_type="audio/mp3"
        )
        return GeminiPart(fileData=GeminiFileData(mimeType=GeminiMimeType.audio_mp3, fileUri=url))
    url = await upload_video_to_comfyapi(cls, payload, wait_label="Uploading video")
    return GeminiPart(fileData=GeminiFileData(mimeType=GeminiMimeType.video_mp4, fileUri=url))


def _media_inline_part(kind: str, payload: Any) -> tuple[GeminiPart, int]:
    """Encode a single media unit as an inline base64 part; returns (part, base64_length)."""
    if kind == "image":
        data = tensor_to_base64_string(payload, mime_type="image/webp")
        mime = GeminiMimeType.image_webp
    elif kind == "audio":
        data = audio_to_base64_string(payload, container_format="mp3", codec_name="libmp3lame")
        mime = GeminiMimeType.audio_mp3
    else:
        data = video_to_base64_string(
            payload, container_format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264
        )
        mime = GeminiMimeType.video_mp4
    return GeminiPart(inlineData=GeminiInlineData(mimeType=mime, data=data)), len(data)


async def build_gemini_media_parts(
    cls: type[IO.ComfyNode],
    images: list[Input.Image],
    audios: list[Input.Audio],
    videos: list[Input.Video],
    *,
    url_budget: int = GEMINI_URL_INPUT_BUDGET,
    max_inline_bytes: int = GEMINI_MAX_INLINE_BYTES,
    video_processing: str | None = None,
) -> list[GeminiPart]:
    """Build Gemini parts for multimodal inputs (images, audio, video).

    fileData URLs are preferred for every media type: the upload is fetched directly by the
    model, keeping the request body tiny regardless of media size. The URL budget is shared
    across all media and assigned largest-first (video, then audio, then images), so that if it
    is ever exhausted the inline-base64 overflow is limited to the smallest items. Total inline
    payload is capped by `max_inline_bytes`.
    """
    units: list[tuple[str, Any]] = (
        [("video", v) for v in videos]
        + [("audio", a) for a in _flatten_audio(audios)]
        + [("image", f) for f in _flatten_images(images)]
    )

    parts: list[GeminiPart] = []
    url_used = 0
    inline_bytes = 0
    for kind, payload in units:
        if url_used < url_budget:
            part = await _media_url_part(cls, kind, payload)
            url_used += 1
        else:
            part, nbytes = _media_inline_part(kind, payload)
            inline_bytes += nbytes
            if inline_bytes > max_inline_bytes:
                detail = f" after the first {url_budget} inputs are uploaded as URLs" if url_budget else ""
                raise ValueError(
                    f"Too much media to send inline (over {max_inline_bytes // (1024 * 1024)}MB{detail}). "
                    "Reduce the number or size of attached media."
                )
        if kind == "video" and video_processing in ("auto", "agentic"):
            part.mediaProcessing = video_processing.upper()
        parts.append(part)
    return parts


def to_interaction_media_part(part: GeminiPart) -> GeminiInteractionMediaPart:
    """Convert a fileData/inlineData GeminiPart into an Interactions API media part."""
    if part.fileData:
        mime = part.fileData.mimeType.value
        return GeminiInteractionMediaPart(type=mime.split("/")[0], uri=part.fileData.fileUri, mime_type=mime)
    mime = part.inlineData.mimeType.value
    return GeminiInteractionMediaPart(type=mime.split("/")[0], data=part.inlineData.data, mime_type=mime)


class GeminiNode(IO.ComfyNode):
    """
    Node to generate text responses from a Gemini model.

    This node allows users to interact with Google's Gemini AI models, providing
    multimodal inputs (text, images, audio, video, files) to generate coherent
    text responses. The node works with the latest Gemini models, handling the
    API communication and response parsing.
    """

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNode",
            display_name="Google Gemini",
            category="partner/text/Gemini",
            description="Generate text responses with Google's Gemini AI model. "
            "You can provide multiple types of inputs (text, images, audio, video) "
            "as context for generating more relevant and meaningful responses.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Text inputs to the model, used to generate a response. "
                    "You can include detailed instructions, questions, or context for the model.",
                ),
                IO.Combo.Input(
                    "model",
                    options=[
                        "gemini-2.5-pro",
                        "gemini-2.5-flash",
                        "gemini-3-pro-preview",
                        "gemini-3-1-pro",
                        "gemini-3-1-flash-lite",
                    ],
                    default="gemini-3-1-pro",
                    tooltip="The Gemini model to use for generating responses.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="When seed is fixed to a specific value, the model makes a best effort to provide "
                    "the same response for repeated requests. Deterministic output isn't guaranteed. "
                    "Also, changing the model or parameter settings, such as the temperature, "
                    "can cause variations in the response even when you use the same seed value. "
                    "By default, a random seed value is used.",
                ),
                IO.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Optional image(s) to use as context for the model. "
                    "To include multiple images, you can use the Batch Images node.",
                ),
                IO.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="Optional audio to use as context for the model.",
                ),
                IO.Video.Input(
                    "video",
                    optional=True,
                    tooltip="Optional video to use as context for the model.",
                ),
                IO.Custom("GEMINI_INPUT_FILES").Input(
                    "files",
                    optional=True,
                    tooltip="Optional file(s) to use as context for the model. "
                    "Accepts inputs from the Gemini Generate Content Input Files node.",
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default="",
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model"]),
                expr="""
                (
                  $m := widgets.model;
                  $contains($m, "gemini-2.5-flash") ? {
                    "type": "list_usd",
                    "usd": [0.0003, 0.0025],
                    "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens"}
                  }
                  : $contains($m, "gemini-2.5-pro") ? {
                    "type": "list_usd",
                    "usd": [0.00125, 0.01],
                    "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
                  }
                  : ($contains($m, "gemini-3-pro-preview") or $contains($m, "gemini-3-1-pro")) ? {
                    "type": "list_usd",
                    "usd": [0.002, 0.012],
                    "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
                  }
                  : $contains($m, "gemini-3-1-flash-lite") ? {
                    "type": "list_usd",
                    "usd": [0.00025, 0.0015],
                    "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
                  }
                  : {"type":"text", "text":"Token-based"}
                )
                """,
            ),
            is_deprecated=True,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: str,
        seed: int,
        images: Input.Image | None = None,
        audio: Input.Audio | None = None,
        video: Input.Video | None = None,
        files: list[GeminiPart] | None = None,
        system_prompt: str = "",
    ) -> IO.NodeOutput:
        if model == "gemini-3-pro-preview":
            model = "gemini-3.1-pro-preview"  # model "gemini-3-pro-preview" will be soon deprecated by Google
        elif model == "gemini-3-1-pro":
            model = "gemini-3.1-pro-preview"
        elif model == "gemini-3-1-flash-lite":
            model = "gemini-3.1-flash-lite-preview"

        parts: list[GeminiPart] = [GeminiPart(text=prompt)]
        if images is not None:
            parts.extend(await create_image_parts(cls, images))
        if audio is not None:
            parts.extend(create_audio_parts(audio))
        if video is not None:
            parts.extend(create_video_parts(video))
        if files is not None:
            parts.extend(files)

        gemini_system_prompt = None
        if system_prompt:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

        response = await sync_op(
            cls,
            endpoint=ApiEndpoint(path=f"{GEMINI_BASE_ENDPOINT}/{model}", method="POST"),
            data=GeminiGenerateContentRequest(
                contents=[
                    GeminiContent(
                        role=GeminiRole.user,
                        parts=parts,
                    )
                ],
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )

        output_text = get_text_from_response(response)
        return IO.NodeOutput(output_text or "Empty response from Gemini model...")


GEMINI_TEXT_PRICE_BADGE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["model"]),
    expr="""
    (
      $m := widgets.model;
      $contains($m, "lite") ? {
        "type": "list_usd",
        "usd": [0.00025, 0.0015],
        "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
      }
      : $contains($m, "neon") ? {
        "type": "list_usd",
        "usd": [0.00429, 0.02145],
        "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
      }
      : ($contains($m, "argon") or $contains($m, "carbon")) ? {
        "type": "list_usd",
        "usd": [0.00572, 0.0286],
        "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
      }
      : ($contains($m, "helium") or $contains($m, "hydrogen") or $contains($m, "3.7 flash") or $contains($m, "3.8 flash")) ? {
        "type": "list_usd",
        "usd": [0.002145, 0.010725],
        "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
      }
      : $contains($m, "3.5 flash") ? {
        "type": "list_usd",
        "usd": [0.0015, 0.009],
        "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
      }
      : {
        "type": "list_usd",
        "usd": [0.002, 0.012],
        "format": { "approximate": true, "separator": "-", "suffix": " per 1K tokens" }
      }
    )
    """,
)


GEMINI_TEXT_MODELS: dict[str, str] = {
    "Gemini Helium": "gemini-helium",
    "Gemini 4 Neon": "gemini-4-neon",
    "Gemini 4 Hydrogen": "gemini-4-hydrogen",
    "Gemini 4 Argon": "gemini-4-argon",
    "Gemini 4 Carbon": "gemini-4-carbon",
    "Gemini 3.8 Flash": "gemini-3.8-flash",
    "Gemini 3.7 Flash": "gemini-3.7-flash",
    "Gemini 3.1 Pro": "gemini-3.1-pro-preview",
    "Gemini 3.5 Flash": "gemini-3.5-flash",
    "Gemini 3.1 Flash-Lite": "gemini-3.1-flash-lite-preview",
}


def _gemini_media_inputs() -> list[Input]:
    return [
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, 17)],
                min=0,
            ),
            tooltip="Optional image(s) to use as context for the model. Up to 16 images.",
        ),
        IO.Autogrow.Input(
            "audio",
            template=IO.Autogrow.TemplateNames(
                IO.Audio.Input("audio"),
                names=["audio_1"],
                min=0,
            ),
            tooltip="Optional audio clip to use as context for the model.",
        ),
        IO.Autogrow.Input(
            "video",
            template=IO.Autogrow.TemplateNames(
                IO.Video.Input("video"),
                names=["video_1"],
                min=0,
            ),
            tooltip="Optional video clip to use as context for the model.",
        ),
    ]


def _gemini_files_input() -> Input:
    return IO.Custom("GEMINI_INPUT_FILES").Input(
        "files",
        optional=True,
        tooltip="Optional file(s) to use as context for the model. "
        "Accepts inputs from the Gemini Input Files node.",
    )


def _gemini_thinking_input(thinking_default: str, thinking_options: list[str] | None) -> Input:
    return IO.Combo.Input(
        "thinking_level",
        options=thinking_options or ["LOW", "HIGH"],
        default=thinking_default,
        tooltip="How hard the model reasons internally before answering. "
        "HIGH improves quality on difficult tasks but costs more (thinking) tokens and is slower.",
    )


def _gemini_sampling_inputs(sampling: bool) -> list[Input]:
    if not sampling:
        return []
    return [
        IO.Float.Input(
            "temperature",
            default=1.0,
            min=0.0,
            max=2.0,
            step=0.01,
            tooltip="Controls randomness. Lower is more focused/deterministic, higher is more creative.",
            advanced=True,
        ),
        IO.Float.Input(
            "top_p",
            default=0.95,
            min=0.0,
            max=1.0,
            step=0.01,
            tooltip="Nucleus sampling: sample from the smallest token set whose cumulative "
            "probability reaches top_p.",
            advanced=True,
        ),
    ]


def _gemini_max_output_tokens_input(max_output_tokens: int) -> Input:
    return IO.Int.Input(
        "max_output_tokens",
        default=32768,
        min=16,
        max=max_output_tokens,
        tooltip="Maximum tokens to generate, including the model's internal thinking. "
        "With thinking_level HIGH, a low value can leave no room for the answer; raise this if "
        "responses come back empty or truncated. The model stops early when finished, so a higher "
        "cap costs nothing extra for short replies.",
        advanced=True,
    )


def _gemini_text_model_inputs(
    thinking_default: str,
    thinking_options: list[str] | None = None,
    *,
    sampling: bool = True,
) -> list[Input]:
    return [
        *_gemini_media_inputs(),
        _gemini_files_input(),
        _gemini_thinking_input(thinking_default, thinking_options),
        *_gemini_sampling_inputs(sampling),
        _gemini_max_output_tokens_input(65536),
    ]


def _gemini_v3_model_inputs(
    thinking_default: str,
    thinking_options: list[str] | None = None,
    *,
    max_output_tokens: int,
    sampling: bool = True,
    agentic_video: bool = False,
    auto_video: bool = False,
) -> list[Input]:
    video_processing_inputs: list[Input] = (
        [
            IO.Combo.Input(
                "video_processing",
                options=["auto", "static", "agentic"] if auto_video else ["static", "agentic"],
                default="static",
                tooltip="How the model reads the attached video. "
                + ("`auto` uses `static` up to about 5 minutes and `agentic` for longer videos; " if auto_video else "")
                + "`static` samples frames at a fixed rate and sends all of them as context; "
                "`agentic` lets the model navigate the timeline itself and load only the frames, "
                "audio or transcript it needs, which usually costs far fewer input tokens on long videos.",
            )
        ]
        if agentic_video
        else []
    )
    return [
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Text input to the model. Include detailed instructions, questions, or context.",
        ),
        *_gemini_media_inputs(),
        *video_processing_inputs,
        _gemini_files_input(),
        _gemini_thinking_input(thinking_default, thinking_options),
        *_gemini_sampling_inputs(sampling),
        _gemini_max_output_tokens_input(max_output_tokens),
        IO.Int.Input(
            "seed",
            default=42,
            min=0,
            max=2147483647,
            control_after_generate=True,
            tooltip="Seed for sampling. Set to 0 for a random seed. Deterministic output isn't guaranteed.",
        ),
        IO.String.Input(
            "system_prompt",
            multiline=True,
            default="",
            advanced=True,
            tooltip="Foundational instructions that dictate the model's behavior.",
        ),
    ]


async def _run_gemini_text(
    cls: type[IO.ComfyNode],
    *,
    prompt: str,
    model_id: str,
    images: list[Input.Image],
    audios: list[Input.Audio],
    videos: list[Input.Video],
    files: list[GeminiPart] | None,
    thinking_level: str,
    temperature: float | None,
    top_p: float | None,
    max_output_tokens: int,
    seed: int,
    system_prompt: str,
    video_processing: str | None = None,
) -> str:
    validate_string(prompt, strip_whitespace=True, min_length=1)

    parts: list[GeminiPart] = [GeminiPart(text=prompt)]
    if images or audios or videos:
        parts.extend(
            await build_gemini_media_parts(cls, images, audios, videos, video_processing=video_processing)
        )
    if files is not None:
        parts.extend(files)

    gemini_system_prompt = None
    if system_prompt:
        gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

    response = await sync_op(
        cls,
        endpoint=ApiEndpoint(path=f"{GEMINI_BASE_ENDPOINT}/{model_id}", method="POST"),
        data=GeminiGenerateContentRequest(
            contents=[
                GeminiContent(
                    role=GeminiRole.user,
                    parts=parts,
                )
            ],
            generationConfig=GeminiGenerationConfig(
                temperature=temperature,
                topP=top_p,
                maxOutputTokens=max_output_tokens,
                seed=seed if seed > 0 else None,
                thinkingConfig=GeminiThinkingConfig(thinkingLevel=thinking_level),
            ),
            systemInstruction=gemini_system_prompt,
        ),
        response_model=GeminiGenerateContentResponse,
    )
    return get_text_from_response(response) or "Empty response from Gemini model..."


class GeminiNodeV2(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNodeV2",
            display_name="Google Gemini",
            category="partner/text/Gemini",
            description="Generate text responses with Google's Gemini models. Provide a text prompt and, "
            "optionally, one or more images, audio clips, videos, or files as multimodal context.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    default="",
                    tooltip="Text input to the model. Include detailed instructions, questions, or context.",
                ),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "Gemini 3.8 Flash",
                            _gemini_text_model_inputs("MEDIUM", ["LOW", "MEDIUM", "HIGH"], sampling=False),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.7 Flash",
                            _gemini_text_model_inputs("MEDIUM", ["LOW", "MEDIUM", "HIGH"]),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.5 Flash",
                            _gemini_text_model_inputs("MEDIUM", ["MINIMAL", "LOW", "MEDIUM", "HIGH"]),
                        ),
                        IO.DynamicCombo.Option("Gemini 3.1 Pro", _gemini_text_model_inputs("HIGH")),
                        IO.DynamicCombo.Option("Gemini 3.1 Flash-Lite", _gemini_text_model_inputs("LOW")),
                    ],
                    tooltip="The Gemini model used to generate the response.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=2147483647,
                    control_after_generate=True,
                    tooltip="Seed for sampling. Set to 0 for a random seed. Deterministic output isn't guaranteed.",
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Foundational instructions that dictate the model's behavior.",
                ),
            ],
            outputs=[
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_TEXT_PRICE_BADGE,
            is_deprecated=True,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: dict,
        seed: int,
        system_prompt: str = "",
    ) -> IO.NodeOutput:
        return IO.NodeOutput(
            await _run_gemini_text(
                cls,
                prompt=prompt,
                model_id=GEMINI_TEXT_MODELS[model["model"]],
                images=[t for t in (model.get("images") or {}).values() if t is not None],
                audios=[a for a in (model.get("audio") or {}).values() if a is not None],
                videos=[v for v in (model.get("video") or {}).values() if v is not None],
                files=model.get("files"),
                thinking_level=model["thinking_level"],
                temperature=model.get("temperature"),
                top_p=model.get("top_p"),
                max_output_tokens=model["max_output_tokens"],
                seed=seed,
                system_prompt=system_prompt,
            )
        )


class GeminiNodeV3(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNodeV3",
            display_name="Google Gemini",
            category="partner/text/Gemini",
            essentials_category="Text Generation",
            description="Generate text responses with Google's Gemini models. Provide a text prompt and, "
            "optionally, one or more images, audio clips, videos, or files as multimodal context.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "Gemini Helium",
                            _gemini_v3_model_inputs(
                                "HIGH",
                                ["MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"],
                                max_output_tokens=65536,
                                sampling=False,
                                agentic_video=True,
                                auto_video=True,
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 4 Neon",
                            _gemini_v3_model_inputs(
                                "HIGH",
                                ["LOW", "MEDIUM", "HIGH", "XHIGH"],
                                max_output_tokens=65536,
                                sampling=False,
                                agentic_video=True,
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 4 Hydrogen",
                            _gemini_v3_model_inputs(
                                "HIGH",
                                ["LOW", "MEDIUM", "HIGH", "XHIGH"],
                                max_output_tokens=65536,
                                sampling=False,
                                agentic_video=True,
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 4 Argon",
                            _gemini_v3_model_inputs(
                                "MEDIUM",
                                ["LOW", "MEDIUM", "HIGH"],
                                max_output_tokens=32768,
                                sampling=False,
                                agentic_video=True,
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 4 Carbon",
                            _gemini_v3_model_inputs(
                                "MEDIUM",
                                ["LOW", "MEDIUM", "HIGH"],
                                max_output_tokens=32768,
                                sampling=False,
                                agentic_video=True,
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.8 Flash",
                            _gemini_v3_model_inputs(
                                "MEDIUM",
                                ["LOW", "MEDIUM", "HIGH"],
                                max_output_tokens=65536,
                                sampling=False,
                                agentic_video=True,
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.7 Flash",
                            _gemini_v3_model_inputs("MEDIUM", ["LOW", "MEDIUM", "HIGH"], max_output_tokens=65536),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.5 Flash",
                            _gemini_v3_model_inputs(
                                "MEDIUM", ["MINIMAL", "LOW", "MEDIUM", "HIGH"], max_output_tokens=65536
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.1 Pro", _gemini_v3_model_inputs("HIGH", max_output_tokens=65536)
                        ),
                        IO.DynamicCombo.Option(
                            "Gemini 3.1 Flash-Lite", _gemini_v3_model_inputs("LOW", max_output_tokens=65536)
                        ),
                    ],
                    tooltip="The Gemini model used to generate the response.",
                ),
            ],
            outputs=[
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_TEXT_PRICE_BADGE,
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        return IO.NodeOutput(
            await _run_gemini_text(
                cls,
                prompt=model["prompt"],
                model_id=GEMINI_TEXT_MODELS[model["model"]],
                images=[t for t in (model.get("images") or {}).values() if t is not None],
                audios=[a for a in (model.get("audio") or {}).values() if a is not None],
                videos=[v for v in (model.get("video") or {}).values() if v is not None],
                files=model.get("files"),
                thinking_level=model["thinking_level"],
                temperature=model.get("temperature"),
                top_p=model.get("top_p"),
                max_output_tokens=model["max_output_tokens"],
                seed=model["seed"],
                system_prompt=model.get("system_prompt") or "",
                video_processing=model.get("video_processing"),
            )
        )


class GeminiInputFiles(IO.ComfyNode):
    """
    Loads and formats input files for use with the Gemini API.

    This node allows users to include text (.txt) and PDF (.pdf) files as input
    context for the Gemini model. Files are converted to the appropriate format
    required by the API and can be chained together to include multiple files
    in a single request.
    """

    @classmethod
    def define_schema(cls):
        """
        For details about the supported file input types, see:
        https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference
        """
        input_dir = folder_paths.get_input_directory()
        input_files = [
            f
            for f in os.scandir(input_dir)
            if f.is_file()
            and (f.name.endswith(".txt") or f.name.endswith(".pdf"))
            and f.stat().st_size < GEMINI_MAX_INPUT_FILE_SIZE
        ]
        input_files = sorted(input_files, key=lambda x: x.name)
        input_files = [f.name for f in input_files]
        return IO.Schema(
            node_id="GeminiInputFiles",
            display_name="Gemini Input Files",
            category="partner/text/Gemini",
            description="Loads and prepares input files to include as inputs for Gemini LLM nodes. "
            "The files will be read by the Gemini model when generating a response. "
            "The contents of the text file count toward the token limit. "
            "🛈 TIP: Can be chained together with other Gemini Input File nodes.",
            inputs=[
                IO.Combo.Input(
                    "file",
                    options=input_files,
                    default=input_files[0] if input_files else None,
                    tooltip="Input files to include as context for the model. "
                    "Only accepts text (.txt) and PDF (.pdf) files for now.",
                ),
                IO.Custom("GEMINI_INPUT_FILES").Input(
                    "GEMINI_INPUT_FILES",
                    optional=True,
                    tooltip="An optional additional file(s) to batch together with the file loaded from this node. "
                    "Allows chaining of input files so that a single message can include multiple input files.",
                ),
            ],
            outputs=[
                IO.Custom("GEMINI_INPUT_FILES").Output(),
            ],
        )

    @classmethod
    def create_file_part(cls, file_path: str) -> GeminiPart:
        mime_type = GeminiMimeType.application_pdf if file_path.endswith(".pdf") else GeminiMimeType.text_plain
        # Use base64 string directly, not the data URI
        with open(file_path, "rb") as f:
            file_content = f.read()
        base64_str = base64.b64encode(file_content).decode("utf-8")

        return GeminiPart(
            inlineData=GeminiInlineData(
                mimeType=mime_type,
                data=base64_str,
            )
        )

    @classmethod
    def execute(cls, file: str, GEMINI_INPUT_FILES: list[GeminiPart] | None = None) -> IO.NodeOutput:
        """Loads and formats input files for Gemini API."""
        if GEMINI_INPUT_FILES is None:
            GEMINI_INPUT_FILES = []
        file_path = folder_paths.get_annotated_filepath(file)
        input_file_content = cls.create_file_part(file_path)
        return IO.NodeOutput([input_file_content] + GEMINI_INPUT_FILES)


class GeminiImage(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiImageNode",
            display_name="Nano Banana (Google Gemini Image)",
            category="partner/image/Gemini",
            description="Edit images synchronously via Google API.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text prompt for generation",
                    default="",
                ),
                IO.Combo.Input(
                    "model",
                    options=["gemini-2.5-flash-image"],
                    tooltip="The Gemini model to use for generating responses.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="When seed is fixed to a specific value, the model makes a best effort to provide "
                    "the same response for repeated requests. Deterministic output isn't guaranteed. "
                    "Also, changing the model or parameter settings, such as the temperature, "
                    "can cause variations in the response even when you use the same seed value. "
                    "By default, a random seed value is used.",
                ),
                IO.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Optional image(s) to use as context for the model. "
                    "To include multiple images, you can use the Batch Images node.",
                ),
                IO.Custom("GEMINI_INPUT_FILES").Input(
                    "files",
                    optional=True,
                    tooltip="Optional file(s) to use as context for the model. "
                    "Accepts inputs from the Gemini Generate Content Input Files node.",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=["auto", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"],
                    default="auto",
                    tooltip="Defaults to matching the output image size to that of your input image, "
                    "or otherwise generates 1:1 squares.",
                    optional=True,
                ),
                IO.Combo.Input(
                    "response_modalities",
                    options=["IMAGE+TEXT", "IMAGE"],
                    tooltip="Choose 'IMAGE' for image-only output, or "
                    "'IMAGE+TEXT' to return both the generated image and a text response.",
                    optional=True,
                    advanced=True,
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default=GEMINI_IMAGE_SYS_PROMPT,
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(),
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                expr="""{"type":"usd","usd":0.039,"format":{"suffix":"/Image (1K)","approximate":true}}""",
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: str,
        seed: int,
        images: Input.Image | None = None,
        files: list[GeminiPart] | None = None,
        aspect_ratio: str = "auto",
        response_modalities: str = "IMAGE+TEXT",
        system_prompt: str = "",
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=True, min_length=1)
        parts: list[GeminiPart] = [GeminiPart(text=prompt)]

        if not aspect_ratio:
            aspect_ratio = "auto"  # for backward compatability with old workflows; to-do remove this in December
        image_config = GeminiImageConfig() if aspect_ratio == "auto" else GeminiImageConfig(aspectRatio=aspect_ratio)

        if images is not None:
            parts.extend(await create_image_parts(cls, images))
        if files is not None:
            parts.extend(files)

        gemini_system_prompt = None
        if system_prompt:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

        response = await sync_op(
            cls,
            ApiEndpoint(path=f"/proxy/vertexai/gemini/{model}", method="POST"),
            data=GeminiImageGenerateContentRequest(
                contents=[
                    GeminiContent(role=GeminiRole.user, parts=parts),
                ],
                generationConfig=GeminiImageGenerationConfig(
                    responseModalities=(["IMAGE"] if response_modalities == "IMAGE" else ["TEXT", "IMAGE"]),
                    imageConfig=image_config,
                ),
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )
        return IO.NodeOutput(await get_image_from_response(response), get_text_from_response(response))


class GeminiImage2(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiImage2Node",
            display_name="Nano Banana Pro (Google Gemini Image)",
            category="partner/image/Gemini",
            description="Generate or edit images synchronously via Google Vertex API.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text prompt describing the image to generate or the edits to apply. "
                    "Include any constraints, styles, or details the model should follow.",
                    default="",
                ),
                IO.Combo.Input(
                    "model",
                    options=["gemini-3-pro-image-preview", "Nano Banana 2 (Gemini 3.1 Flash Image)"],
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="When the seed is fixed to a specific value, the model makes a best effort to provide "
                    "the same response for repeated requests. Deterministic output isn't guaranteed. "
                    "Also, changing the model or parameter settings, such as the temperature, "
                    "can cause variations in the response even when you use the same seed value. "
                    "By default, a random seed value is used.",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=["auto", "1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"],
                    default="auto",
                    tooltip="If set to 'auto', matches your input image's aspect ratio; "
                    "if no image is provided, a 16:9 square is usually generated.",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=["1K", "2K", "4K"],
                    tooltip="Target output resolution. For 2K/4K the native Gemini upscaler is used.",
                ),
                IO.Combo.Input(
                    "response_modalities",
                    options=["IMAGE+TEXT", "IMAGE"],
                    tooltip="Choose 'IMAGE' for image-only output, or "
                    "'IMAGE+TEXT' to return both the generated image and a text response.",
                    advanced=True,
                ),
                IO.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Optional reference image(s). "
                    "To include multiple images, use the Batch Images node (up to 14).",
                ),
                IO.Custom("GEMINI_INPUT_FILES").Input(
                    "files",
                    optional=True,
                    tooltip="Optional file(s) to use as context for the model. "
                    "Accepts inputs from the Gemini Generate Content Input Files node.",
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default=GEMINI_IMAGE_SYS_PROMPT,
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(),
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_IMAGE_2_PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: str,
        seed: int,
        aspect_ratio: str,
        resolution: str,
        response_modalities: str,
        images: Input.Image | None = None,
        files: list[GeminiPart] | None = None,
        system_prompt: str = "",
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=True, min_length=1)
        if model == "Nano Banana 2 (Gemini 3.1 Flash Image)":
            model = "gemini-3.1-flash-image"
        elif model == "gemini-3-pro-image-preview":
            model = "gemini-3-pro-image"

        parts: list[GeminiPart] = [GeminiPart(text=prompt)]
        if images is not None:
            if get_number_of_images(images) > 14:
                raise ValueError("The current maximum number of supported images is 14.")
            parts.extend(await create_image_parts(cls, images))
        if files is not None:
            parts.extend(files)

        image_config = GeminiImageConfig(imageSize=resolution)
        if aspect_ratio != "auto":
            image_config.aspectRatio = aspect_ratio

        gemini_system_prompt = None
        if system_prompt:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

        response = await sync_op(
            cls,
            ApiEndpoint(path=f"/proxy/vertexai/gemini/{model}", method="POST"),
            data=GeminiImageGenerateContentRequest(
                contents=[
                    GeminiContent(role=GeminiRole.user, parts=parts),
                ],
                generationConfig=GeminiImageGenerationConfig(
                    responseModalities=(["IMAGE"] if response_modalities == "IMAGE" else ["TEXT", "IMAGE"]),
                    imageConfig=image_config,
                ),
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )
        return IO.NodeOutput(await get_image_from_response(response), get_text_from_response(response))


class GeminiNanoBanana2(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNanoBanana2",
            display_name="Nano Banana 2",
            category="partner/image/Gemini",
            description="Generate or edit images synchronously via Google Vertex API.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text prompt describing the image to generate or the edits to apply. "
                    "Include any constraints, styles, or details the model should follow.",
                    default="",
                ),
                IO.Combo.Input(
                    "model",
                    options=["Nano Banana 2 (Gemini 3.1 Flash Image)"],
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="When the seed is fixed to a specific value, the model makes a best effort to provide "
                    "the same response for repeated requests. Deterministic output isn't guaranteed. "
                    "Also, changing the model or parameter settings, such as the temperature, "
                    "can cause variations in the response even when you use the same seed value. "
                    "By default, a random seed value is used.",
                ),
                IO.Combo.Input(
                    "aspect_ratio",
                    options=[
                        "auto",
                        "1:1",
                        "2:3",
                        "3:2",
                        "3:4",
                        "4:3",
                        "4:5",
                        "5:4",
                        "9:16",
                        "16:9",
                        "21:9",
                    ],
                    default="auto",
                    tooltip="If set to 'auto', matches your input image's aspect ratio; "
                    "if no image is provided, a 16:9 square is usually generated.",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=["1K", "2K", "4K"],
                    tooltip="Target output resolution. For 2K/4K the native Gemini upscaler is used.",
                ),
                IO.Combo.Input(
                    "response_modalities",
                    options=["IMAGE", "IMAGE+TEXT"],
                    advanced=True,
                ),
                IO.Combo.Input(
                    "thinking_level",
                    options=["MINIMAL", "HIGH"],
                ),
                IO.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Optional reference image(s). "
                    "To include multiple images, use the Batch Images node (up to 14).",
                ),
                IO.Custom("GEMINI_INPUT_FILES").Input(
                    "files",
                    optional=True,
                    tooltip="Optional file(s) to use as context for the model. "
                    "Accepts inputs from the Gemini Generate Content Input Files node.",
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default=GEMINI_IMAGE_SYS_PROMPT,
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(),
                IO.String.Output(),
                IO.Image.Output(
                    display_name="thought_image",
                    tooltip="First image from the model's thinking process. "
                    "Only available with thinking_level HIGH and IMAGE+TEXT modality.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_IMAGE_2_PRICE_BADGE,
            is_deprecated=True,
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        model: str,
        seed: int,
        aspect_ratio: str,
        resolution: str,
        response_modalities: str,
        thinking_level: str,
        images: Input.Image | None = None,
        files: list[GeminiPart] | None = None,
        system_prompt: str = "",
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=True, min_length=1)
        if model == "Nano Banana 2 (Gemini 3.1 Flash Image)":
            model = "gemini-3.1-flash-image-preview"

        parts: list[GeminiPart] = [GeminiPart(text=prompt)]
        if images is not None:
            if get_number_of_images(images) > 14:
                raise ValueError("The current maximum number of supported images is 14.")
            parts.extend(await create_image_parts(cls, images))
        if files is not None:
            parts.extend(files)

        image_config = GeminiImageConfig(imageSize=resolution)
        if aspect_ratio != "auto":
            image_config.aspectRatio = aspect_ratio

        gemini_system_prompt = None
        if system_prompt:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

        response = await sync_op(
            cls,
            ApiEndpoint(path=f"/proxy/vertexai/gemini/{model}", method="POST"),
            data=GeminiImageGenerateContentRequest(
                contents=[
                    GeminiContent(role=GeminiRole.user, parts=parts),
                ],
                generationConfig=GeminiImageGenerationConfig(
                    responseModalities=(["IMAGE"] if response_modalities == "IMAGE" else ["TEXT", "IMAGE"]),
                    imageConfig=image_config,
                    thinkingConfig=GeminiThinkingConfig(thinkingLevel=thinking_level),
                ),
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )
        return IO.NodeOutput(
            await get_image_from_response(response),
            get_text_from_response(response),
            await get_image_from_response(response, thought=True),
        )


def _nano_banana_2_v2_model_inputs(resolutions: list[str], thinking_levels: list[str], thinking_default: str):
    return [
        IO.Combo.Input(
            "aspect_ratio",
            options=[
                "auto",
                "1:1",
                "2:3",
                "3:2",
                "3:4",
                "4:3",
                "4:5",
                "5:4",
                "9:16",
                "16:9",
                "21:9",
                "1:4",
                "4:1",
                "8:1",
                "1:8",
            ],
            default="auto",
            tooltip="If set to 'auto', matches your input image's aspect ratio; "
            "if no image is provided, a 16:9 square is usually generated.",
        ),
        IO.Combo.Input(
            "resolution",
            options=resolutions,
            tooltip="Target output resolution.",
        ),
        IO.Combo.Input(
            "thinking_level",
            options=thinking_levels,
            default=thinking_default,
        ),
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, 15)],
                min=0,
            ),
            tooltip="Optional reference image(s). Up to 14 images total.",
        ),
        IO.Custom("GEMINI_INPUT_FILES").Input(
            "files",
            optional=True,
            tooltip="Optional file(s) to use as context for the model. "
                    "Accepts inputs from the Gemini Generate Content Input Files node.",
        ),
    ]


class GeminiNanoBanana2V2(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNanoBanana2V2",
            display_name="Nano Banana 2.1",
            category="partner/image/Gemini",
            description="Generate or edit images synchronously via Google Vertex API.",
            inputs=[
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text prompt describing the image to generate or the edits to apply. "
                    "Include any constraints, styles, or details the model should follow.",
                    default="",
                ),
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option(
                            "Gemini Nano Banana 2.1",
                            _nano_banana_2_v2_model_inputs(
                                resolutions=["1K", "2K", "4K"],
                                thinking_levels=["MINIMAL", "MEDIUM", "HIGH"],
                                thinking_default="MEDIUM",
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Nano Banana 2 (Gemini 3.1 Flash Image)",
                            _nano_banana_2_v2_model_inputs(
                                resolutions=["1K", "2K", "4K"],
                                thinking_levels=["MINIMAL", "HIGH"],
                                thinking_default="MINIMAL",
                            ),
                        ),
                        IO.DynamicCombo.Option(
                            "Nano Banana 2 Lite",
                            _nano_banana_2_v2_model_inputs(
                                resolutions=["1K"],
                                thinking_levels=["MINIMAL", "HIGH"],
                                thinking_default="MINIMAL",
                            ),
                        ),
                    ],
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="When the seed is fixed to a specific value, the model makes a best effort to provide "
                    "the same response for repeated requests. Deterministic output isn't guaranteed. "
                    "Also, changing the model or parameter settings, such as the temperature, "
                    "can cause variations in the response even when you use the same seed value. "
                    "By default, a random seed value is used.",
                ),
                IO.Combo.Input(
                    "response_modalities",
                    options=["IMAGE", "IMAGE+TEXT"],
                    advanced=True,
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default=GEMINI_IMAGE_SYS_PROMPT,
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior.",
                    advanced=True,
                ),
                IO.Float.Input(
                    "temperature",
                    default=1.0,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    optional=True,
                    tooltip="Controls randomness in generation. Lower is more focused/deterministic.",
                    advanced=True,
                ),
                IO.Float.Input(
                    "top_p",
                    default=0.95,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    optional=True,
                    tooltip="Nucleus sampling threshold. Lower is more focused, higher more diverse.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(),
                IO.String.Output(),
                IO.Image.Output(
                    display_name="thought_image",
                    tooltip="First image from the model's thinking process. "
                    "Only available with IMAGE+TEXT modality.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.resolution", "model.thinking_level"]),
                expr="""
                (
                  $contains(widgets.model, "lite")
                    ? {"type":"usd","usd": 0.0408, "format":{"suffix":"/Image","approximate":true}}
                    : $contains(widgets.model, "banana 2.1")
                      ? (
                          $r := $lookup(widgets, "model.resolution");
                          $t := $lookup(widgets, "model.thinking_level");
                          $image := {"1k": 0.048048, "2k": 0.072072, "4k": 0.162162};
                          $thinking := {"minimal": 0, "medium": 0.010725, "high": 0.01769625};
                          {
                            "type":"usd",
                            "usd": $lookup($image, $r) + $lookup($thinking, $t),
                            "format":{"suffix":"/Image","approximate":true}
                          }
                        )
                      : (
                          $r := $lookup(widgets, "model.resolution");
                          $prices := {"1k": 0.0835, "2k": 0.1217, "4k": 0.1848};
                          {"type":"usd","usd": $lookup($prices, $r), "format":{"suffix":"/Image","approximate":true}}
                        )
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
        response_modalities: str,
        system_prompt: str = "",
        temperature: float = 1.0,
        top_p: float = 0.95,
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=True, min_length=1)
        model_choice = model["model"]
        if model_choice == "Gemini Nano Banana 2.1":
            model_id = "gemini-nano-banana-2.1"
            temperature = top_p = None
        elif model_choice == "Nano Banana 2 (Gemini 3.1 Flash Image)":
            model_id = "gemini-3.1-flash-image"
        elif model_choice == "Nano Banana 2 Lite":
            model_id = "gemini-3.1-flash-lite-image"
        else:
            model_id = model_choice

        images = model.get("images") or {}
        parts: list[GeminiPart] = [GeminiPart(text=prompt)]
        if images:
            image_tensors: list[Input.Image] = [t for t in images.values() if t is not None]
            if image_tensors:
                if sum(get_number_of_images(t) for t in image_tensors) > 14:
                    raise ValueError("The current maximum number of supported images is 14.")
                parts.extend(await create_image_parts(cls, image_tensors))
        files = model.get("files")
        if files is not None:
            parts.extend(files)

        image_config = GeminiImageConfig(imageSize=model["resolution"])
        if model["aspect_ratio"] != "auto":
            image_config.aspectRatio = model["aspect_ratio"]

        gemini_system_prompt = None
        if system_prompt:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

        response = await sync_op(
            cls,
            ApiEndpoint(path=f"/proxy/vertexai/gemini/{model_id}", method="POST"),
            data=GeminiImageGenerateContentRequest(
                contents=[
                    GeminiContent(role=GeminiRole.user, parts=parts),
                ],
                generationConfig=GeminiImageGenerationConfig(
                    responseModalities=(["IMAGE"] if response_modalities == "IMAGE" else ["TEXT", "IMAGE"]),
                    imageConfig=image_config,
                    thinkingConfig=GeminiThinkingConfig(thinkingLevel=model["thinking_level"]),
                    temperature=temperature,
                    topP=top_p,
                ),
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )
        return IO.NodeOutput(
            await get_image_from_response(response),
            get_text_from_response(response),
            await get_image_from_response(response, thought=True),
        )


NANO_BANANA_3_ASPECT_RATIOS = [
    "auto",
    "1:1",
    "2:3",
    "3:2",
    "3:4",
    "4:3",
    "4:5",
    "5:4",
    "9:16",
    "16:9",
    "21:9",
    "1:4",
    "4:1",
    "1:8",
    "8:1",
]


def _standard_aspect_ratio(image: Input.Image) -> str | None:
    ratio = image.shape[2] / image.shape[1]
    for name in NANO_BANANA_3_ASPECT_RATIOS[1:]:
        width, height = name.split(":")
        if abs(ratio * int(height) / int(width) - 1) < 0.01:
            return name
    return None


def _fit_nano_banana_3_mask_base(image: Input.Image) -> Input.Image:
    image = image[..., :3]
    height, width = image.shape[1:3]
    tiles = math.ceil(width / 32) * math.ceil(height / 32)
    if tiles > 4096:
        scale = math.sqrt(4096 * 32 * 32 / (width * height))
        new_width, new_height = int(width * scale) // 32 * 32, int(height * scale) // 32 * 32
        new_width, new_height = min(new_width, 8 * new_height), min(new_height, 8 * new_width)
    elif tiles < 256:
        scale = math.sqrt(256 * 32 * 32 / (width * height))
        new_width, new_height = math.ceil(width * scale), math.ceil(height * scale)
    else:
        return image
    return common_upscale(image.movedim(-1, 1), new_width, new_height, "lanczos", "disabled").movedim(1, -1)


def _nano_banana_3_batches(images: list[Input.Image]) -> list[Input.Image]:
    images = pad_images_to_common_channels(images)
    first_size = images[0].shape[1:3]
    if len(images) > 1 and all(image.shape[1:3] == first_size for image in images):
        return [torch.cat(images, dim=0)]
    return images


def _nano_banana_3_preset(name: str) -> IO.DynamicCombo.Option:
    return IO.DynamicCombo.Option(
        name,
        [
            IO.Combo.Input(
                "aspect_ratio",
                options=NANO_BANANA_3_ASPECT_RATIOS,
                default="auto",
                tooltip="'auto' lets the model choose. At 2K and above with input images, it uses the first "
                "image's ratio if it is in this list; otherwise the output follows the input's shape.",
            ),
        ],
    )


class GeminiNanoBanana3(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNanoBanana3",
            display_name="Gemini Nano Banana 3",
            category="partner/image/Gemini",
            description="Generate or edit images with Gemini Nano Banana 3.",
            inputs=[
                IO.Autogrow.Input(
                    "images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, 15)],
                        min=0,
                    ),
                    tooltip="Optional reference images, up to 14.",
                ),
                IO.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Paint what should change in image 1 in white, including shadows, and describe only "
                    "that change. Gray above 50% counts as white, so soft edges have no effect, and the edit can "
                    "blend slightly past the edge. The output keeps image 1's size, resized into the 512 x 512 to "
                    "2048 x 2048 range if needed - resolution is ignored.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Text prompt describing the image to generate or the edits to apply.",
                    default="",
                ),
                IO.DynamicCombo.Input(
                    "resolution",
                    options=[
                        _nano_banana_3_preset("1K"),
                        _nano_banana_3_preset("2K"),
                        _nano_banana_3_preset("4K"),
                        _nano_banana_3_preset("8K"),
                        IO.DynamicCombo.Option(
                            "custom",
                            [
                                IO.Int.Input("width", default=1536, min=512, max=5632, step=32),
                                IO.Int.Input("height", default=1024, min=512, max=5632, step=32),
                            ],
                        ),
                    ],
                    tooltip="Output size. 'custom' sets exact pixels: width × height at most 2048 × 2048 pixels "
                    "in total, aspect ratio up to 8:1.",
                ),
                IO.Combo.Input(
                    "background",
                    options=["auto", "opaque", "transparent"],
                    default="auto",
                    tooltip="'transparent' returns images with an alpha channel. 'auto' lets the model decide.",
                ),
                IO.Combo.Input(
                    "thinking_level",
                    options=["MINIMAL", "MEDIUM", "HIGH"],
                    default="MEDIUM",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The model ignores the seed. Change it to run the node again with the same inputs.",
                ),
                IO.Combo.Input(
                    "response_modalities",
                    options=["IMAGE", "IMAGE+TEXT"],
                    advanced=True,
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default=GEMINI_IMAGE_SYS_PROMPT,
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior. "
                    "Not sent with a mask: Google's mask edits do not accept a system prompt.",
                    advanced=True,
                ),
                IO.Combo.Input(
                    "input_detail",
                    options=["auto", "low", "medium", "high", "ultra_high"],
                    default="auto",
                    optional=True,
                    tooltip="How much detail the model reads from each input image. It rarely changes results; "
                    "higher levels cost slightly more. 'auto' uses Google's default (high). "
                    "With a mask, image 1 always uses the default.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.Image.Output(
                    display_name="images",
                    is_output_list=True,
                    tooltip="Same-size images come out as one batch. If sizes differ, each image comes out "
                    "separately and the next nodes run once per image.",
                ),
                IO.String.Output(display_name="text"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["resolution", "thinking_level"], inputs=["mask"]),
                expr="""
                (
                  $image := {"1k": 0.048048, "2k": 0.072072, "4k": 0.162162, "8k": 0.486486, "custom": 0.072072};
                  $thinking := {"minimal": 0, "medium": 0.010725, "high": 0.01769625};
                  $t := $lookup($thinking, widgets.thinking_level);
                  inputs.mask.connected
                    ? {
                        "type":"range_usd",
                        "min_usd": 0.048048 + $t,
                        "max_usd": 0.072072 + $t,
                        "format":{"suffix":"/Image","approximate":true}
                      }
                    : {
                        "type":"usd",
                        "usd": $lookup($image, widgets.resolution) + $t,
                        "format":{"suffix":"/Image","approximate":true}
                      }
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        resolution: dict,
        background: str,
        thinking_level: str,
        images: dict,
        seed: int,
        response_modalities: str,
        mask: Input.Mask | None = None,
        system_prompt: str = "",
        input_detail: str = "auto",
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=True, min_length=1)
        image_tensors = [t for t in images.values() if t is not None]
        image_config = GeminiImageConfig(background=background.upper())
        if mask is not None:
            if not image_tensors:
                raise ValueError("A mask needs image 1 to edit.")
            height, width = image_tensors[0].shape[1:3]
            if max(width, height) > 8 * min(width, height):
                raise ValueError(f"Image 1 ({width}x{height}) is too elongated for a mask edit: the aspect ratio must not exceed 8:1.")
            image_tensors[0] = _fit_nano_banana_3_mask_base(image_tensors[0])
            mask = resize_mask_to_image(mask[:1], image_tensors[0][:1], allow_gradient=False)
            if not mask.any():
                raise ValueError("The mask is empty: paint the area to change in white.")
        elif resolution["resolution"] == "custom":
            width, height = resolution["width"], resolution["height"]
            if width * height > 2048 * 2048:
                raise ValueError(
                    f"Custom size {width}x{height} is too large: width × height must not exceed 2048 × 2048 pixels."
                )
            if max(width, height) > 8 * min(width, height):
                raise ValueError(
                    f"Custom size {width}x{height} is too elongated: the aspect ratio must not exceed 8:1."
                )
            image_config.imageSize = f"{width}x{height}"
        else:
            image_config.imageSize = resolution["resolution"]
            if resolution["aspect_ratio"] != "auto":
                image_config.aspectRatio = resolution["aspect_ratio"]
            elif image_tensors and resolution["resolution"] != "1K":
                image_config.aspectRatio = _standard_aspect_ratio(image_tensors[0])

        parts: list[GeminiPart] = [GeminiPart(text=prompt)]
        if image_tensors:
            image_parts = await create_image_parts(cls, image_tensors)
            if input_detail != "auto":
                for part in (image_parts[1:] if mask is not None else image_parts):
                    part.mediaResolution = GeminiMediaResolution(level=f"MEDIA_RESOLUTION_{input_detail.upper()}")
            if mask is not None:
                image_parts[0].imageMetadata = GeminiImageMetadata(referenceType="BASE_IMAGE")
                mask_image = convert_mask_to_image(mask)
                image_parts.append(
                    GeminiPart(
                        inlineData=GeminiInlineData(
                            mimeType=GeminiMimeType.image_png,
                            data=tensor_to_base64_string(mask_image, total_pixels=None),
                        ),
                        imageMetadata=GeminiImageMetadata(referenceType="MASK"),
                    )
                )
            parts.extend(image_parts)

        gemini_system_prompt = None
        if system_prompt and mask is None:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)

        response = await sync_op(
            cls,
            ApiEndpoint(path=f"{GEMINI_BASE_ENDPOINT}/gemini-nano-banana-pro-3", method="POST"),
            data=GeminiImageGenerateContentRequest(
                contents=[GeminiContent(role=GeminiRole.user, parts=parts)],
                generationConfig=GeminiImageGenerationConfig(
                    responseModalities=(["IMAGE"] if response_modalities == "IMAGE" else ["TEXT", "IMAGE"]),
                    imageConfig=image_config,
                    thinkingConfig=GeminiThinkingConfig(thinkingLevel=thinking_level),
                ),
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )
        output_images = _nano_banana_3_batches(await get_images_from_response(response, thought=False))
        return IO.NodeOutput(output_images, get_text_from_response(response))


class GeminiNanoBanana3Upscale(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNanoBanana3Upscale",
            display_name="Gemini Nano Banana 3 Upscale",
            category="partner/image/Gemini",
            description="Upscale images with Gemini Nano Banana 3. The model redraws fine detail, "
            "so small text and textures can change.",
            inputs=[
                IO.Image.Input("image", tooltip="Each image of a batch is upscaled and billed separately."),
                IO.Combo.Input(
                    "resolution",
                    options=["2K", "4K", "8K"],
                    default="4K",
                    tooltip="2K: 2x, up to about 4 MP. 4K: 4x for inputs up to about 2 MP, otherwise 2x, up to "
                    "about 16.7 MP. 8K: 4x, needs an input larger than about 2 MP or with a 4096 px long side. "
                    "Inputs already at the limit come back at the limit size, which can be smaller than the input.",
                ),
            ],
            outputs=[
                IO.Image.Output(
                    display_name="images",
                    is_output_list=True,
                    tooltip="Same-size images come out as one batch. If sizes differ, each image comes out "
                    "separately and the next nodes run once per image.",
                ),
            ],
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
                  $range := {"2k": [0.048048, 0.072072], "4k": [0.072072, 0.162162]};
                  widgets.resolution = "8k"
                    ? {"type":"usd","usd": 0.486486,"format":{"suffix":"/Image","approximate":true}}
                    : {
                        "type":"range_usd",
                        "min_usd": $lookup($range, widgets.resolution)[0],
                        "max_usd": $lookup($range, widgets.resolution)[1],
                        "format":{"suffix":"/Image","approximate":true}
                      }
                )
                """,
            ),
        )

    @classmethod
    async def execute(cls, image: Input.Image, resolution: str) -> IO.NodeOutput:
        height, width = image.shape[1:3]
        if max(width, height) > 8 * min(width, height):
            raise ValueError(f"Image {width}x{height} is too elongated: the aspect ratio must not exceed 8:1.")
        output_options = GeminiImageOutputOptions()
        if resolution == "8K" and image.shape[-1] == 3:
            output_options = GeminiImageOutputOptions(mimeType="image/jpeg", compressionQuality=95)
        semaphore = asyncio.Semaphore(4)

        async def upscale(frame: Input.Image) -> list[Input.Image]:
            async with semaphore:
                png = tensor_to_bytesio(frame, total_pixels=None)
                while png.getbuffer().nbytes > GEMINI_FILE_URI_MAX_BYTES:
                    pixels = frame.shape[1] * frame.shape[2] * GEMINI_FILE_URI_MAX_BYTES / png.getbuffer().nbytes
                    frame = downscale_image_tensor(frame, total_pixels=int(pixels * 0.9))
                    png = tensor_to_bytesio(frame, total_pixels=None)
                image_url = await upload_file_to_comfyapi(cls, png, png.name, "image/png")
                response = await sync_op(
                    cls,
                    ApiEndpoint(path=f"{GEMINI_BASE_ENDPOINT}/gemini-nano-banana-pro-3", method="POST"),
                    data=GeminiImageGenerateContentRequest(
                        contents=[
                            GeminiContent(
                                role=GeminiRole.user,
                                parts=[
                                    GeminiPart(fileData=GeminiFileData(mimeType=GeminiMimeType.image_png, fileUri=image_url))
                                ],
                            )
                        ],
                        generationConfig=GeminiImageGenerationConfig(
                            responseModalities=["IMAGE"],
                            imageConfig=GeminiImageConfig(
                                task="UPSCALE", imageSize=resolution, imageOutputOptions=output_options
                            ),
                        ),
                    ),
                    response_model=GeminiGenerateContentResponse,
                )
                if not response.candidates or not get_parts_by_type(response, "image/*"):
                    reason = "no image returned"
                    if response.candidates:
                        first = response.candidates[0]
                        reason = get_text_from_response(response).strip() or first.finishMessage or first.finishReason or reason
                    elif response.promptFeedback and response.promptFeedback.blockReason:
                        reason = response.promptFeedback.blockReasonMessage or response.promptFeedback.blockReason
                    raise ValueError(f"Gemini did not upscale the image: {reason}")
                return await get_images_from_response(response, thought=False)

        tasks = [asyncio.create_task(upscale(image[i : i + 1])) for i in range(image.shape[0])]
        try:
            results = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return IO.NodeOutput(_nano_banana_3_batches([output for outputs in results for output in outputs]))


async def _image_from_part(part: GeminiPart) -> Image.Image:
    if part.inlineData:
        buf = BytesIO(base64.b64decode(part.inlineData.data))
    else:
        buf = BytesIO()
        await download_url_to_bytesio(part.fileData.fileUri, buf)
    image = Image.open(buf)
    image.load()
    return image


def _view_box(svg: str) -> str:
    match = re.search(r'viewBox\s*=\s*["\']([^"\']+)', svg)
    return match.group(1) if match else ""


async def _svg_from_part(part: GeminiPart) -> str:
    if part.inlineData:
        return base64.b64decode(part.inlineData.data).decode("utf-8")
    buf = BytesIO()
    await download_url_to_bytesio(part.fileData.fileUri, buf)
    return buf.getvalue().decode("utf-8")


async def _svg_layering_parts(
    response: GeminiGenerateContentResponse,
) -> tuple[list[str], list[GeminiPart], list[GeminiPart]]:
    image_parts = [p for p in get_parts_by_type(response, "image/*") if not p.thought]
    svg_parts = [p for p in image_parts if _mime_matches((p.inlineData or p.fileData).mimeType, "image/svg+xml")]
    svg_ids = {id(p) for p in svg_parts}
    raster_parts = [p for p in image_parts if id(p) not in svg_ids]
    ordered = [p for c in response.candidates or [] if c.content for p in c.content.parts or []]
    calls = [i for i, p in enumerate(ordered) if p.toolCall and "svg_code" in (p.toolCall.args or {})]
    if not calls and not svg_parts:
        reasons = [
            c.finishMessage or c.finishReason
            for c in response.candidates or []
            if c.finishMessage or (c.finishReason and c.finishReason.upper() != "STOP")
        ]
        model_message = get_text_from_response(response).strip()[:500]
        details = "; ".join(reasons) or (f"Model response: {model_message}" if model_message else "")
        raise ValueError(f"Gemini did not return an SVG. {details}".strip())
    position = {id(p): i for i, p in enumerate(ordered)}
    if svg_parts:
        boundary = position[id(svg_parts[0])]
        passes = [await _svg_from_part(p) for p in svg_parts]
    else:
        boundary = calls[-1]
        passes = [ordered[i].toolCall.args["svg_code"] for i in calls]
    renders = [p for p in raster_parts if position[id(p)] > boundary]
    if not renders:
        raise ValueError("Gemini returned an SVG without its rendered preview, so the layers cannot be matched.")
    picked, view_boxes = [], set()
    for index in reversed(range(len(passes))):
        if len(picked) < len(renders) and _view_box(passes[index]) not in view_boxes:
            view_boxes.add(_view_box(passes[index]))
            picked.append(index)
    for index in reversed(range(len(passes))):
        if len(picked) < len(renders) and index not in picked:
            picked.append(index)
    documents = [passes[i] for i in sorted(picked)]
    return documents, [p for p in raster_parts if position[id(p)] < boundary], renders


def _renders_for(documents: list[str], renders: list[Image.Image]) -> list[Image.Image]:
    if len(documents) == 1:
        return [renders[-1]]
    remaining, paired = list(range(len(renders))), []
    for svg in documents:
        size = re.split(r"[\s,]+", _view_box(svg).strip())[2:4]
        ratio = float(size[0]) / float(size[1]) if len(size) == 2 and float(size[1]) else None
        index = min(remaining or range(len(renders)),
                    key=lambda i, ratio=ratio: abs(renders[i].width / renders[i].height - ratio) if ratio else 0)
        if index in remaining:
            remaining.remove(index)
        paired.append(renders[index])
    return paired


class GeminiNanoBanana3SVG(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiNanoBanana3SVG",
            display_name="Gemini Nano Banana 3 SVG",
            category="partner/image/Gemini",
            description="Turn a design into an editable layered SVG, edit it, or create a new one from a prompt "
            "with Gemini Nano Banana 3.",
            inputs=[
                IO.Autogrow.Input(
                    "images",
                    template=IO.Autogrow.TemplateNames(
                        IO.Image.Input("image"),
                        names=[f"image_{i}" for i in range(1, 15)],
                        min=0,
                    ),
                    tooltip="Optional designs to convert or reference images, up to 14.",
                ),
                IO.String.Input(
                    "prompt",
                    multiline=True,
                    tooltip="Describe the SVG to create, or the conversion and edits to apply to the input design.",
                    default="",
                ),
                IO.Combo.Input(
                    "resolution",
                    options=["1K", "2K"],
                    tooltip="Sharpness of the photos embedded in the SVG when zoomed in or printed. "
                    "Both look the same at normal size.",
                ),
                IO.Combo.Input(
                    "thinking_level",
                    options=["MINIMAL", "MEDIUM", "HIGH"],
                    default="MEDIUM",
                    tooltip="Higher levels add more vector detail but take longer and cost more.",
                ),
                IO.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="The model ignores the seed. Change it to run the node again with the same inputs.",
                ),
                IO.String.Input(
                    "system_prompt",
                    multiline=True,
                    default=GEMINI_IMAGE_SYS_PROMPT,
                    optional=True,
                    tooltip="Foundational instructions that dictate an AI's behavior.",
                    advanced=True,
                ),
            ],
            outputs=[
                IO.SVG.Output(display_name="svg"),
                IO.Image.Output(
                    display_name="image",
                    is_output_list=True,
                    tooltip="Google's own render of the final design.",
                ),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["thinking_level"]),
                expr="""
                (
                  $ranges := {"minimal": [0.05, 0.2], "medium": [0.18, 0.45], "high": [0.4, 0.9]};
                  $range := $lookup($ranges, widgets.thinking_level);
                  {"type":"range_usd","min_usd": $range[0],"max_usd": $range[1],"format":{"approximate":true}}
                )
                """,
            ),
        )

    @classmethod
    async def execute(
        cls,
        prompt: str,
        resolution: str,
        thinking_level: str,
        images: dict,
        seed: int,
        system_prompt: str = "",
    ) -> IO.NodeOutput:
        validate_string(prompt, strip_whitespace=True, min_length=1)
        image_tensors = [t for t in images.values() if t is not None]
        parts: list[GeminiPart] = [GeminiPart(text=prompt)]
        if image_tensors:
            parts.extend(await create_image_parts(cls, image_tensors))
        gemini_system_prompt = None
        if system_prompt:
            gemini_system_prompt = GeminiSystemInstructionContent(parts=[GeminiTextPart(text=system_prompt)], role=None)
        response = await sync_op(
            cls,
            ApiEndpoint(path=f"{GEMINI_BASE_ENDPOINT}/gemini-nano-banana-pro-3", method="POST"),
            data=GeminiImageGenerateContentRequest(
                contents=[GeminiContent(role=GeminiRole.user, parts=parts)],
                generationConfig=GeminiImageGenerationConfig(
                    responseModalities=["TEXT", "IMAGE"],
                    imageConfig=GeminiImageConfig(imageSize=resolution, task="SVG_LAYERING"),
                    thinkingConfig=GeminiThinkingConfig(thinkingLevel=thinking_level),
                ),
                systemInstruction=gemini_system_prompt,
            ),
            response_model=GeminiGenerateContentResponse,
        )
        documents, candidate_parts, render_parts = await _svg_layering_parts(response)
        candidates = list(await asyncio.gather(*(_image_from_part(p) for p in candidate_parts)))
        renders = list(await asyncio.gather(*(_image_from_part(p) for p in render_parts)))
        if sum(len(image_references(svg)) for svg in documents) > len(candidates):
            candidates += [tensor_to_pil(t[i], total_pixels=None) for t in image_tensors for i in range(t.shape[0])]
        svgs, used_renders = [], []
        for svg, render in zip(documents, _renders_for(documents, renders)):
            if image_references(svg):
                svg = await asyncio.to_thread(embed_matched_layers, svg, candidates, render)
            svgs.append(BytesIO((await embed_fonts(svg)).encode("utf-8")))
            used_renders.append(bytesio_to_image_tensor(pil_to_bytesio(render)))
        if all(r.shape == used_renders[0].shape for r in used_renders):
            used_renders = [torch.cat(used_renders, dim=0)]
        return IO.NodeOutput(SVG(svgs), used_renders)


OMNI_MAX_IMAGES = 14
OMNI_MAX_VIDEOS = 3
OMNI_URI_DELIVERY_RESOLUTIONS = ("1080p", "4k")

OMNI_MODELS: dict[str, str] = {
    "Omni Flash": "gemini-omni-flash-preview",
    "Omni Flash 1.1": "gemini-omni-1.1-flash",
    "Omni Flash 1.2": "gemini-omni-1.2-flash",
}


def _omni_flash_inputs() -> list[Input]:
    """Per-model inputs for the Omni video DynamicCombo (prompt + reference media + sampling)."""
    return [
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Describe the video to generate. Specify the length and aspect ratio directly in the "
            'prompt, e.g. "a 6-second clip in 16:9". Length may be 3-10 seconds; the aspect ratio must be '
            "16:9 (landscape) or 9:16 (portrait). The output is 720p, 24 FPS, with audio.",
        ),
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, OMNI_MAX_IMAGES + 1)],
                min=0,
            ),
            tooltip=f"Optional reference image(s) to guide or animate the video. Up to {OMNI_MAX_IMAGES} images.",
        ),
        IO.Autogrow.Input(
            "videos",
            template=IO.Autogrow.TemplateNames(
                IO.Video.Input("video"),
                names=[f"video_{i}" for i in range(1, OMNI_MAX_VIDEOS + 1)],
                min=0,
            ),
            tooltip=f"Optional reference video(s) to guide or edit. Up to {OMNI_MAX_VIDEOS} videos, "
            f"each up to 10 seconds long.",
        ),
        IO.Float.Input(
            "temperature",
            default=1.0,
            min=0.0,
            max=2.0,
            step=0.01,
            tooltip="Controls randomness. Lower is more focused/deterministic, higher is more varied.",
            advanced=True,
        ),
        IO.Float.Input(
            "top_p",
            default=0.95,
            min=0.0,
            max=1.0,
            step=0.01,
            tooltip="Nucleus sampling: sample from the smallest token set whose cumulative probability reaches top_p.",
            advanced=True,
        ),
    ]


class GeminiVideoOmni(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiVideoOmni",
            display_name="Google Gemini Omni (Video)",
            category="partner/video/Gemini",
            essentials_category="Video Generation",
            description="Generate a video with audio from a text prompt using Google's Gemini Omni Flash model. "
            "Optionally provide reference images and/or videos to guide or edit the result. Describe the desired "
            "length (3-10s) and aspect ratio (16:9 or 9:16) directly in the prompt.",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option("Omni Flash", _omni_flash_inputs()),
                    ],
                    tooltip="The Gemini video model used to generate the video.",
                ),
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
            outputs=[
                IO.Video.Output(),
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            is_deprecated=True,
            price_badge=IO.PriceBadge(
                expr='{"type":"usd","usd":0.1449,"format":{"suffix":"/second","approximate":true}}'
            ),
        )

    @classmethod
    async def execute(cls, model: dict, seed: int) -> IO.NodeOutput:
        prompt = model.get("prompt") or ""
        validate_string(prompt, strip_whitespace=True, min_length=1)
        model_id = OMNI_MODELS[model["model"]]

        images = [t for t in (model.get("images") or {}).values() if t is not None]
        videos = [v for v in (model.get("videos") or {}).values() if v is not None]
        if sum(get_number_of_images(t) for t in images) > OMNI_MAX_IMAGES:
            raise ValueError(f"The current maximum number of supported images is {OMNI_MAX_IMAGES}.")
        if len(videos) > OMNI_MAX_VIDEOS:
            raise ValueError(f"The current maximum number of supported videos is {OMNI_MAX_VIDEOS}.")
        for video in videos:
            validate_video_duration(video, max_duration=10)

        parts: list[GeminiInteractionTextPart | GeminiInteractionMediaPart] = []
        if images or videos:
            # The Interactions API accepts video only inline or as a Files API URI, not as an HTTP URL.
            media_parts = await build_gemini_media_parts(
                cls, [], [], videos, url_budget=0, max_inline_bytes=GEMINI_INTERACTIONS_MAX_INLINE_BYTES
            )
            video_inline_bytes = sum(len(p.inlineData.data) for p in media_parts)
            media_parts += await build_gemini_media_parts(
                cls, images, [], [], max_inline_bytes=GEMINI_INTERACTIONS_MAX_INLINE_BYTES - video_inline_bytes
            )
            parts.extend(to_interaction_media_part(p) for p in media_parts)
        parts.append(GeminiInteractionTextPart(text=prompt))
        interaction = await sync_op(
            cls,
            ApiEndpoint(path=GEMINI_INTERACTIONS_ENDPOINT, method="POST"),
            data=GeminiInteractionRequest(
                model=model_id,
                input=parts,
                generation_config=GeminiInteractionGenerationConfig(
                    temperature=model.get("temperature", 1.0),
                    top_p=model.get("top_p", 0.95),
                ),
            ),
            response_model=GeminiInteraction,
            asset_urls=True,
        )
        if interaction.status != "completed":
            model_message = get_text_from_interaction(interaction).strip()
            raise ValueError(
                f"Gemini interaction did not complete (status: {interaction.status})."
                + (f" Model response: {model_message}" if model_message else "")
            )
        return IO.NodeOutput(
            await get_video_from_interaction(interaction, cls=cls),
            get_text_from_interaction(interaction),
        )


def _omni_task_input(with_extend: bool) -> Input:
    return IO.Combo.Input(
        "task_type",
        options=["auto", "text_to_video", "image_to_video", "reference_to_video", "edit"]
        + (["extend"] if with_extend else []),
        default="auto",
        tooltip="What to do with the prompt and the attached media. With 'auto' the model decides. "
        "'text_to_video' generates from the prompt alone and rejects attached media. 'image_to_video' "
        "animates one image, or interpolates from a starting frame to an ending frame when two are "
        "attached. 'reference_to_video' treats the attached media as subject references. "
        "'edit' rewrites exactly one attached video"
        + (", and 'extend' appends new footage to it, so the output starts with the input video." if with_extend else "."),
    )


def _omni_seed_input() -> Input:
    return IO.Int.Input(
        "seed",
        default=42,
        min=0,
        max=2147483647,
        control_after_generate=True,
        tooltip="Seed controls whether the node should re-run; results are non-deterministic regardless of seed.",
    )


def _omni_v2_flash_inputs() -> list[Input]:
    return [
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Describe the video to generate, or the edit to apply to an attached video. Specify the "
            'length directly in the prompt, e.g. "a 6-second clip"; length may be 3-10 seconds. '
            "The output is 720p, 24 FPS, with audio.",
        ),
        IO.Combo.Input(
            "aspect_ratio",
            options=["16:9", "9:16"],
            default="16:9",
            tooltip="Output aspect ratio: 16:9 (landscape) or 9:16 (portrait). "
            "The 'edit' task keeps the aspect ratio of the input video instead.",
        ),
        _omni_task_input(with_extend=False),
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, OMNI_MAX_IMAGES + 1)],
                min=0,
            ),
            tooltip=f"Optional reference image(s) to guide or animate the video. Up to {OMNI_MAX_IMAGES} images.",
        ),
        IO.Autogrow.Input(
            "videos",
            template=IO.Autogrow.TemplateNames(
                IO.Video.Input("video"),
                names=[f"video_{i}" for i in range(1, OMNI_MAX_VIDEOS + 1)],
                min=0,
            ),
            tooltip=f"Optional reference video(s) to guide or edit. Up to {OMNI_MAX_VIDEOS} videos, "
            f"each up to 10 seconds long.",
        ),
        IO.Float.Input(
            "temperature",
            default=1.0,
            min=0.0,
            max=2.0,
            step=0.01,
            tooltip="Controls randomness. Lower is more focused/deterministic, higher is more varied.",
            advanced=True,
        ),
        IO.Float.Input(
            "top_p",
            default=0.95,
            min=0.0,
            max=1.0,
            step=0.01,
            tooltip="Nucleus sampling: sample from the smallest token set whose cumulative probability reaches top_p.",
            advanced=True,
        ),
        _omni_seed_input(),
    ]


def _omni_v2_flash_1_1_inputs() -> list[Input]:
    return [
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Describe the video to generate, or the edit to apply to an attached video. Specify the "
            'length directly in the prompt, e.g. "a 6-second clip" or, for the \'extend\' task, "extend by 5 seconds"; '
            "the generated length may be 3-10 seconds and defaults to 10. The output has audio.",
        ),
        IO.Combo.Input(
            "resolution",
            options=["360p", "720p", "1080p", "4k"],
            default="720p",
            tooltip="Output resolution.",
        ),
        IO.Combo.Input(
            "aspect_ratio",
            options=["16:9", "9:16"],
            default="16:9",
            tooltip="Output aspect ratio: 16:9 (landscape) or 9:16 (portrait). "
            "The 'edit' and 'extend' tasks keep the aspect ratio of the input video instead.",
        ),
        _omni_task_input(with_extend=True),
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, OMNI_MAX_IMAGES + 1)],
                min=0,
            ),
            tooltip=f"Optional reference image(s) to guide or animate the video. Up to {OMNI_MAX_IMAGES} images; "
            "with the 'image_to_video' task the first one is the starting frame and an optional second one "
            "is the ending frame.",
        ),
        IO.Autogrow.Input(
            "videos",
            template=IO.Autogrow.TemplateNames(
                IO.Video.Input("video"),
                names=[f"video_{i}" for i in range(1, OMNI_MAX_VIDEOS + 1)],
                min=0,
            ),
            tooltip=f"Optional reference video(s) to guide or edit. Up to {OMNI_MAX_VIDEOS} videos, "
            f"each up to 10 seconds long.",
        ),
        _omni_seed_input(),
    ]


def _omni_v2_flash_1_2_inputs() -> list[Input]:
    return [
        IO.String.Input(
            "prompt",
            multiline=True,
            default="",
            tooltip="Describe the video to generate, or the edit to apply to an attached video. Specify the "
            'length directly in the prompt, e.g. "a 6-second clip" or, for the \'extend\' task, "extend by 5 seconds"; '
            "the generated length may be 3-15 seconds, and 'extend' adds at most 10 seconds.",
        ),
        IO.Combo.Input(
            "resolution",
            options=["360p", "720p", "1080p", "4k"],
            default="720p",
            tooltip="Output resolution.",
        ),
        IO.Combo.Input(
            "aspect_ratio",
            options=["16:9", "9:16"],
            default="16:9",
            tooltip="Output aspect ratio: 16:9 (landscape) or 9:16 (portrait). "
            "The 'edit' and 'extend' tasks keep the aspect ratio of the input video instead.",
        ),
        _omni_task_input(with_extend=True),
        IO.Autogrow.Input(
            "images",
            template=IO.Autogrow.TemplateNames(
                IO.Image.Input("image"),
                names=[f"image_{i}" for i in range(1, OMNI_MAX_IMAGES + 1)],
                min=0,
            ),
            tooltip=f"Optional reference image(s) to guide or animate the video. Up to {OMNI_MAX_IMAGES} images; "
            "with the 'image_to_video' task the first one is the starting frame and an optional second one "
            "is the ending frame.",
        ),
        IO.Autogrow.Input(
            "videos",
            template=IO.Autogrow.TemplateNames(
                IO.Video.Input("video"),
                names=[f"video_{i}" for i in range(1, OMNI_MAX_VIDEOS + 1)],
                min=0,
            ),
            tooltip=f"Optional reference video(s) to guide or edit. Up to {OMNI_MAX_VIDEOS} videos, "
            "each up to 15 seconds long. The 'extend' task accepts up to 25 seconds, "
            "and its result can be at most 30 seconds.",
        ),
        _omni_seed_input(),
    ]



class GeminiVideoOmniV2(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiVideoOmniV2",
            display_name="Google Gemini Omni (Video)",
            category="partner/video/Gemini",
            essentials_category="Video Generation",
            description="Generate a video with audio from a text prompt using Google's Gemini Omni Flash models. "
            "Optionally provide reference images and/or videos to guide or edit the result. Describe the desired "
            "length directly in the prompt (3-15s for Omni Flash 1.2, 3-10s for older models).",
            inputs=[
                IO.DynamicCombo.Input(
                    "model",
                    options=[
                        IO.DynamicCombo.Option("Omni Flash 1.2", _omni_v2_flash_1_2_inputs()),
                        IO.DynamicCombo.Option("Omni Flash 1.1", _omni_v2_flash_1_1_inputs()),
                        IO.DynamicCombo.Option("Omni Flash", _omni_v2_flash_inputs()),
                    ],
                    tooltip="The Gemini video model used to generate the video.",
                ),
            ],
            outputs=[
                IO.Video.Output(),
                IO.String.Output(),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=IO.PriceBadge(
                depends_on=IO.PriceBadgeDepends(widgets=["model", "model.resolution"]),
                expr="""
                (
                  $prices := widgets.model = "omni flash 1.2"
                    ? {"360p": 0.0331, "720p": 0.0994, "1080p": 0.1491, "4k": 0.2982}
                    : {"360p": 0.0483, "720p": 0.1449, "1080p": 0.2174, "4k": 0.4349};
                  $r := $lookup(widgets, "model.resolution");
                  {"type":"usd","usd": $lookup($prices, $r ? $r : "720p"),
                   "format":{"suffix":"/second","approximate":true}}
                )
                """,
            ),
        )

    @classmethod
    async def execute(cls, model: dict) -> IO.NodeOutput:
        prompt = model.get("prompt") or ""
        validate_string(prompt, strip_whitespace=True, min_length=1)
        model_id = OMNI_MODELS[model["model"]]
        task = model["task_type"]

        images = [t for t in (model.get("images") or {}).values() if t is not None]
        videos = [v for v in (model.get("videos") or {}).values() if v is not None]
        total_images = sum(get_number_of_images(t) for t in images)
        if total_images > OMNI_MAX_IMAGES:
            raise ValueError(f"The current maximum number of supported images is {OMNI_MAX_IMAGES}.")
        if len(videos) > OMNI_MAX_VIDEOS:
            raise ValueError(f"The current maximum number of supported videos is {OMNI_MAX_VIDEOS}.")
        max_video_duration = 10.1
        if model["model"] == "Omni Flash 1.2":
            max_video_duration = 25.1 if task == "extend" else 15.1
        for video in videos:
            validate_video_duration(video, max_duration=max_video_duration)
        if task == "text_to_video" and (images or videos):
            raise ValueError("The 'text_to_video' task generates from the prompt alone; detach the reference media.")
        if task == "image_to_video" and videos:
            raise ValueError(
                "The 'image_to_video' task takes images only; detach the video(s) or use 'reference_to_video'."
            )
        if task == "image_to_video" and not 1 <= total_images <= 2:
            raise ValueError(
                "The 'image_to_video' task takes one image as the starting frame, "
                "and an optional second one as the ending frame."
            )
        if task in ("edit", "extend") and len(videos) != 1:
            raise ValueError(f"The '{task}' task requires exactly one input video.")

        parts: list[GeminiInteractionTextPart | GeminiInteractionMediaPart] = []
        if images or videos:
            # The Interactions API accepts video only inline or as a Files API URI, not as an HTTP URL.
            media_parts = await build_gemini_media_parts(
                cls, [], [], videos, url_budget=0, max_inline_bytes=GEMINI_INTERACTIONS_MAX_INLINE_BYTES
            )
            video_inline_bytes = sum(len(p.inlineData.data) for p in media_parts)
            media_parts += await build_gemini_media_parts(
                cls, images, [], [], max_inline_bytes=GEMINI_INTERACTIONS_MAX_INLINE_BYTES - video_inline_bytes
            )
            parts.extend(to_interaction_media_part(p) for p in media_parts)
        parts.append(GeminiInteractionTextPart(text=prompt))

        resolution = model.get("resolution")
        response_format = GeminiInteractionResponseFormat(
            resolution=resolution,
            aspect_ratio=None if task in ("edit", "extend") else model["aspect_ratio"],
            delivery="uri" if resolution in OMNI_URI_DELIVERY_RESOLUTIONS else None,
        )
        generation_config = None
        if task != "auto" or "temperature" in model:
            generation_config = GeminiInteractionGenerationConfig(
                temperature=model.get("temperature"),
                top_p=model.get("top_p"),
                video_config=GeminiInteractionVideoConfig(task=task) if task != "auto" else None,
            )

        interaction = await sync_op(
            cls,
            ApiEndpoint(path=GEMINI_INTERACTIONS_ENDPOINT, method="POST"),
            data=GeminiInteractionRequest(
                model=model_id,
                input=parts,
                generation_config=generation_config,
                response_format=response_format,
            ),
            response_model=GeminiInteraction,
            asset_urls=True,
        )
        if interaction.status != "completed":
            model_message = get_text_from_interaction(interaction).strip()
            raise ValueError(
                f"Gemini interaction did not complete (status: {interaction.status})."
                + (f" Model response: {model_message}" if model_message else "")
            )
        return IO.NodeOutput(
            await get_video_from_interaction(interaction, cls=cls),
            get_text_from_interaction(interaction),
        )


GEMINI_DECISION_MODELS = ["gemini-decision-2", "gemini-decision-1"]
GEMINI_DECISION_PRICE_BADGE = IO.PriceBadge(
    expr="""{"type":"usd","usd":0.143,"format":{"approximate":true,"suffix":" per 1M tokens"}}""",
)


def _decision_inputs() -> list[Input]:
    return [
        *_gemini_media_inputs(),
        IO.String.Input(
            "text",
            multiline=True,
            force_input=True,
            optional=True,
            tooltip="The text the question is about, such as a prompt or an LLM response.",
        ),
    ]


def _decision_labels(items: dict[str, Any], count: int, unit: str) -> list[str]:
    labels = []
    for name, item in items.items():
        n = count(item)
        labels.extend([name] if n == 1 else [f"{name}, {unit} {i}" for i in range(1, n + 1)])
    return labels


async def _decision_input(
    cls: type[IO.ComfyNode],
    text: str,
    images: dict[str, Input.Image],
    audio: dict[str, Input.Audio],
    video: dict[str, Input.Video],
) -> list[GeminiInteractionTextPart | GeminiInteractionMediaPart]:
    images = {name: image for name, image in images.items() if image is not None}
    audio = {name: clip for name, clip in audio.items() if clip is not None}
    video = {name: clip for name, clip in video.items() if clip is not None}
    blocks: list[GeminiInteractionTextPart | GeminiInteractionMediaPart] = []
    if text.strip():
        blocks.append(GeminiInteractionTextPart(text=f"text:\n{text}\n"))
    labels = (
        list(video)
        + _decision_labels(audio, lambda clip: clip["waveform"].shape[0], "clip")
        + _decision_labels(images, get_number_of_images, "frame")
    )
    if labels:
        parts = await build_gemini_media_parts(cls, list(images.values()), list(audio.values()), list(video.values()))
        for label, part in zip(labels, parts):
            blocks.append(GeminiInteractionTextPart(text=f"{label}:\n"))
            blocks.append(to_interaction_media_part(part))
    if not blocks:
        raise ValueError("Connect text, an image, audio or video for the question to be about.")
    return blocks


async def _run_gemini_decision(
    cls: type[IO.ComfyNode],
    model: str,
    question: GeminiDecisionNoulQuestion | GeminiDecisionChoiceQuestion | GeminiDecisionScoreQuestion,
    blocks: list[GeminiInteractionTextPart | GeminiInteractionMediaPart],
) -> GeminiDecisionAnswer:
    response = await sync_op(
        cls,
        ApiEndpoint(path=GEMINI_DECISIONS_ENDPOINT, method="POST"),
        response_model=GeminiDecisionResponse,
        data=GeminiDecisionRequest(model=model, input=blocks, questions={"answer": question}),
    )
    return response.answers["answer"]


def _parse_decision_options(options: str) -> list[str]:
    names: list[str] = []
    for number, line in enumerate(options.splitlines(), 1):
        name = line.strip()
        if not name:
            continue
        if len(name) > 128:
            raise ValueError(f"The option on line {number} is longer than 128 characters.")
        if not name.isprintable():
            raise ValueError(f"The option on line {number} contains an invisible or control character.")
        if list(map(str.casefold, name)) in (list(map(str.casefold, n)) for n in names):
            raise ValueError(f"The option '{name}' is listed twice. Options must differ by more than letter case.")
        names.append(name)
    if not 2 <= len(names) <= 255:
        raise ValueError(f"Give 2 to 255 options, one per line. Got {len(names)}.")
    return names


class GeminiDecisionYesNo(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiDecisionYesNo",
            display_name="Google Gemini Decision (Yes/No)",
            category="partner/text/Gemini",
            description="Ask a yes/no question about text, images, audio or video. "
            "Connect `result` to an If/Else Switch node to choose between two paths.",
            search_aliases=["if", "condition", "check", "filter", "classify", "verify", "yes no", "boolean"],
            inputs=[
                IO.Combo.Input("model", options=GEMINI_DECISION_MODELS),
                IO.String.Input(
                    "question",
                    multiline=True,
                    default="Is there a person in the image?",
                    tooltip="A question with a yes or no answer about what is connected. "
                    "Ask it so that yes is the case you act on. With several inputs, use the socket names, "
                    "for example 'Does image_2 show the same person as image_1?'",
                ),
                IO.Float.Input(
                    "threshold",
                    default=0.5,
                    min=0.01,
                    max=0.99,
                    step=0.01,
                    tooltip="The answer is yes when the probability of yes is at least this value. "
                    "Clear yes answers score about 0.97 to 0.99 with gemini-decision-2 "
                    "and about 0.85 to 0.92 with gemini-decision-1.",
                ),
                *_decision_inputs(),
            ],
            outputs=[
                IO.Boolean.Output(display_name="result"),
                IO.String.Output(display_name="answer"),
                IO.Float.Output(display_name="probability"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_DECISION_PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        question: str,
        threshold: float,
        images: IO.Autogrow.Type,
        audio: IO.Autogrow.Type,
        video: IO.Autogrow.Type,
        text: str = "",
    ) -> IO.NodeOutput:
        validate_string(question, field_name="question", min_length=1, max_length=5000)
        validate_string(text, field_name="text", max_length=20000)
        blocks = await _decision_input(cls, text, images, audio, video)
        answer = await _run_gemini_decision(cls, model, GeminiDecisionNoulQuestion(instructions=question), blocks)
        result = answer.noul >= threshold
        verdict = "yes" if result else "no"
        PromptServer.instance.send_progress_text(f"{verdict} · {answer.noul:.2f}", cls.hidden.unique_id)
        return IO.NodeOutput(result, verdict, answer.noul)


class GeminiDecisionChoice(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiDecisionChoice",
            display_name="Google Gemini Decision (Choice)",
            category="partner/text/Gemini",
            description="Pick one of your options for text, images, audio or video. "
            "Connect `choice` to a Branch node whose inputs carry the option names, or use `option_index`.",
            search_aliases=["classify", "category", "route", "select", "label", "choose"],
            inputs=[
                IO.Combo.Input("model", options=GEMINI_DECISION_MODELS),
                IO.String.Input(
                    "question",
                    multiline=True,
                    default="What style is the image?",
                    tooltip="The question the options answer. With several inputs, use the socket names, "
                    "for example 'Which season is shown in image_1?'",
                ),
                IO.String.Input(
                    "options",
                    multiline=True,
                    default="photo\nillustration\n3d render\nanime\nsketch\nother",
                    tooltip="One option per line, used exactly as typed. "
                    "Add an option such as `other` for inputs that fit none of them.",
                ),
                *_decision_inputs(),
            ],
            outputs=[
                IO.String.Output(display_name="choice"),
                IO.Int.Output(
                    display_name="option_index",
                    tooltip="Position of the chosen option in the options list, starting at 0.",
                ),
                IO.Float.Output(display_name="confidence"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_DECISION_PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        question: str,
        options: str,
        images: IO.Autogrow.Type,
        audio: IO.Autogrow.Type,
        video: IO.Autogrow.Type,
        text: str = "",
    ) -> IO.NodeOutput:
        validate_string(question, field_name="question", min_length=1, max_length=5000)
        validate_string(text, field_name="text", max_length=20000)
        names = _parse_decision_options(options)
        blocks = await _decision_input(cls, text, images, audio, video)
        answer = await _run_gemini_decision(
            cls,
            model,
            GeminiDecisionChoiceQuestion(instructions=question, criteria={name: "" for name in names}),
            blocks,
        )
        PromptServer.instance.send_progress_text(f"{answer.choice} · {answer.confidence:.2f}", cls.hidden.unique_id)
        return IO.NodeOutput(answer.choice, names.index(answer.choice), answer.confidence)


class GeminiDecisionPickImage(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiDecisionPickImage",
            display_name="Google Gemini Decision (Pick Image)",
            category="partner/text/Gemini",
            description="Pick one image from a batch. Connect `index` to Get Image from Batch to keep the picked image.",
            search_aliases=["pick best", "best image", "select image", "best of", "rank images"],
            inputs=[
                IO.Combo.Input("model", options=GEMINI_DECISION_MODELS),
                IO.String.Input(
                    "question",
                    multiline=True,
                    default="Which image best matches the prompt in text? "
                    "If there is no text, which image has the best quality?",
                    tooltip="Which image to pick. Connect the prompt to `text` to pick the image that matches it best.",
                ),
                IO.Image.Input("images", tooltip="The images to choose from, 2 to 64."),
                IO.String.Input(
                    "text",
                    multiline=True,
                    force_input=True,
                    optional=True,
                    tooltip="The text the question is about, such as the prompt the images were made from.",
                ),
            ],
            outputs=[
                IO.Int.Output(display_name="index"),
                IO.Float.Output(display_name="confidence"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_DECISION_PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        question: str,
        images: Input.Image,
        text: str = "",
    ) -> IO.NodeOutput:
        validate_string(question, field_name="question", min_length=1, max_length=5000)
        validate_string(text, field_name="text", max_length=20000)
        count = get_number_of_images(images)
        if not 2 <= count <= 64:
            raise ValueError(f"Pick Image takes 2 to 64 images, got {count}.")
        names = [f"images, frame {i}" for i in range(1, count + 1)]
        blocks = await _decision_input(cls, text, {"images": images}, {}, {})
        answer = await _run_gemini_decision(
            cls,
            model,
            GeminiDecisionChoiceQuestion(instructions=question, criteria={name: "" for name in names}),
            blocks,
        )
        index = names.index(answer.choice)
        PromptServer.instance.send_progress_text(
            f"image {index + 1} of {count} · {answer.confidence:.2f}", cls.hidden.unique_id
        )
        return IO.NodeOutput(index, answer.confidence)


class GeminiDecisionScore(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiDecisionScore",
            display_name="Google Gemini Decision (Score)",
            category="partner/text/Gemini",
            description="Rate text, images, audio or video from 1 to 10. "
            "Connect `result` to an If/Else Switch node to act on the score.",
            search_aliases=["rate", "rating", "quality", "grade", "judge", "evaluate"],
            inputs=[
                IO.Combo.Input("model", options=GEMINI_DECISION_MODELS),
                IO.String.Input(
                    "question",
                    multiline=True,
                    default="Rate the technical quality of the image from 1 (worst) to 10 (best).",
                    tooltip="What to rate, on a scale from 1 to 10. Say what 1 and 10 mean, as in the example.",
                ),
                IO.Float.Input(
                    "threshold",
                    default=6.0,
                    min=1.0,
                    max=10.0,
                    step=0.1,
                    tooltip="`result` is true when the score is at least this value. "
                    "Clean, sharp images score about 7 to 8.5, badly damaged ones about 2 to 5.",
                ),
                *_decision_inputs(),
            ],
            outputs=[
                IO.Boolean.Output(display_name="result"),
                IO.Float.Output(display_name="score"),
            ],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_DECISION_PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        question: str,
        threshold: float,
        images: IO.Autogrow.Type,
        audio: IO.Autogrow.Type,
        video: IO.Autogrow.Type,
        text: str = "",
    ) -> IO.NodeOutput:
        validate_string(question, field_name="question", min_length=1, max_length=5000)
        validate_string(text, field_name="text", max_length=20000)
        blocks = await _decision_input(cls, text, images, audio, video)
        answer = await _run_gemini_decision(
            cls,
            model,
            GeminiDecisionScoreQuestion(instructions=question, criteria=[str(i) for i in range(1, 11)]),
            blocks,
        )
        score = answer.score + 1
        result = score >= threshold
        PromptServer.instance.send_progress_text(
            f"{score:.1f} / 10 · {'pass' if result else 'fail'}", cls.hidden.unique_id
        )
        return IO.NodeOutput(result, score)


GEMINI_TTS_MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
GEMINI_TTS_PRICE_BADGE = IO.PriceBadge(
    depends_on=IO.PriceBadgeDepends(widgets=["model"]),
    expr="""{"type":"usd","usd":widgets.model = "gemini-3.8-flash-lite-tts" ? 0.02574 : 0.03861,"format":{"suffix":"/minute","approximate":true}}""",
)


def _gemini_tts_model_input() -> Input:
    return IO.Combo.Input(
        "model",
        options=GEMINI_TTS_MODELS,
        default="gemini-3.8-flash-tts",
        tooltip="Flash-Lite is faster and cheaper but can skip the end of long Chinese or Japanese text "
        "and misread long lists of numbers.",
    )


def _gemini_tts_voice_input(name: str, default_voice: str) -> Input:
    return IO.DynamicCombo.Input(
        name,
        options=[
            IO.DynamicCombo.Option(
                language,
                [
                    IO.Combo.Input(
                        "voice",
                        options=list(voices),
                        default=default_voice if default_voice in voices else next(iter(voices)),
                    )
                ],
            )
            for language, voices in GEMINI_TTS_VOICES.items()
        ],
        tooltip="Any voice can speak other languages; this list groups voices by their native accent.",
    )


def _gemini_tts_voice_id(picked: dict, key: str) -> str:
    return GEMINI_TTS_VOICES[picked[key]][picked["voice"]]


async def _run_gemini_tts(
    cls: type[IO.ComfyNode], model: str, parts: list[GeminiSpeechPart], speech_config: GeminiSpeechConfig
) -> Input.Audio:
    response = await router_op(
        cls,
        f"vertexai/{model}",
        response_model=GeminiGenerateContentResponse,
        data=GeminiSpeechRequest(
            contents=[GeminiSpeechContent(role=GeminiRole.user, parts=parts)],
            generationConfig=GeminiSpeechGenerationConfig(responseModalities=["AUDIO"], speechConfig=speech_config),
        ),
    )
    for candidate in response.candidates or []:
        for part in (candidate.content.parts if candidate.content else None) or []:
            if part.inlineData and part.inlineData.data:
                return audio_bytes_to_audio_input(base64.b64decode(part.inlineData.data))
    feedback = response.promptFeedback
    if feedback and feedback.blockReason:
        raise ValueError(f"Gemini blocked the request: {feedback.blockReasonMessage or feedback.blockReason}.")
    reasons = [c.finishReason for c in response.candidates or [] if c.finishReason]
    raise ValueError(f"Gemini returned no audio (finish reason: {', '.join(reasons) or 'none'}).")


def _parse_gemini_dialog(text: str, names: list[str], styles: list[str]) -> list[GeminiSpeechPart]:
    pattern = re.compile(
        rf"^(?:({re.escape(names[0])})|{re.escape(names[1])})\s*(?:\(([^)]*)\))?\s*:\s*(.*)$", re.IGNORECASE
    )
    turns: list[list[str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = pattern.match(line)
        if match:
            index = 0 if match.group(1) is not None else 1
            turns.append([names[index], (match.group(2) or "").strip() or styles[index], match.group(3).strip()])
        elif turns:
            turns[-1][2] = f"{turns[-1][2]}\n{line}".strip()
        else:
            raise ValueError(f'Start the text with "{names[0]}:" or "{names[1]}:" (the speaker names set below).')
    parts = [
        GeminiSpeechPart(text=line, speechMetadata=GeminiSpeechMetadata(speaker=speaker, style=style or None))
        for speaker, style, line in turns
        if line
    ]
    if not parts:
        raise ValueError("Write at least one line after a speaker name.")
    return parts


class GeminiTextToSpeech(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiTextToSpeech",
            display_name="Google Gemini Text to Speech",
            category="partner/audio/Gemini",
            description="Turn text into speech with Google's Gemini 3.8 TTS models, "
            "in voices grouped by language and accent.",
            inputs=[
                _gemini_tts_model_input(),
                IO.String.Input(
                    "text",
                    multiline=True,
                    default="Welcome to ComfyUI. Today we will build a simple workflow together, one node at a time.",
                    tooltip="Spoken word for word, up to 5,000 characters. Tags such as <laugh>, <sigh> or "
                    "<short pause> are performed; directions like 'cheerfully' belong in style, "
                    "otherwise they are read aloud.",
                ),
                _gemini_tts_voice_input("language", "Kore (female, firm)"),
                IO.String.Input(
                    "style",
                    default="",
                    tooltip="How to speak, e.g. 'warm and calm' or 'whispering'. "
                    "Leave empty for the voice's natural delivery.",
                ),
                _omni_seed_input(),
            ],
            outputs=[IO.Audio.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_TTS_PRICE_BADGE,
        )

    @classmethod
    async def execute(cls, model: str, text: str, language: dict, style: str, seed: int) -> IO.NodeOutput:
        validate_string(text, field_name="text", min_length=1, max_length=5000)
        style = style.strip()
        part = GeminiSpeechPart(text=text, speechMetadata=GeminiSpeechMetadata(style=style) if style else None)
        voice = GeminiVoiceConfig(voice=_gemini_tts_voice_id(language, "language"))
        return IO.NodeOutput(await _run_gemini_tts(cls, model, [part], GeminiSpeechConfig(voiceConfig=voice)))


class GeminiTextToDialog(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="GeminiTextToDialog",
            display_name="Google Gemini Text to Dialog",
            category="partner/audio/Gemini",
            description="Turn a two-person script into one dialog track with Google's Gemini 3.8 TTS models. "
            "Write one line per turn as 'Name: text'.",
            inputs=[
                _gemini_tts_model_input(),
                IO.String.Input(
                    "text",
                    multiline=True,
                    default="Speaker 1: Hi! Did you see the new workflow?\nSpeaker 2: I did. It renders twice as fast.",
                    tooltip="One line per turn as 'Name: text', using the speaker names below, up to 5,000 "
                    "characters. 'Name (whispering): text' sets a style for that line. "
                    "Lines without a name continue the previous turn.",
                ),
                IO.String.Input("speaker_1_name", default="Speaker 1"),
                _gemini_tts_voice_input("speaker_1_language", "Kore (female, firm)"),
                IO.String.Input(
                    "speaker_1_style",
                    default="",
                    tooltip="Applied to all of this speaker's lines unless a line sets its own (style).",
                ),
                IO.String.Input("speaker_2_name", default="Speaker 2"),
                _gemini_tts_voice_input("speaker_2_language", "Charon (male, informative)"),
                IO.String.Input(
                    "speaker_2_style",
                    default="",
                    tooltip="Applied to all of this speaker's lines unless a line sets its own (style).",
                ),
                _omni_seed_input(),
            ],
            outputs=[IO.Audio.Output()],
            hidden=[
                IO.Hidden.auth_token_comfy_org,
                IO.Hidden.api_key_comfy_org,
                IO.Hidden.unique_id,
            ],
            is_api_node=True,
            price_badge=GEMINI_TTS_PRICE_BADGE,
        )

    @classmethod
    async def execute(
        cls,
        model: str,
        text: str,
        speaker_1_name: str,
        speaker_1_language: dict,
        speaker_1_style: str,
        speaker_2_name: str,
        speaker_2_language: dict,
        speaker_2_style: str,
        seed: int,
    ) -> IO.NodeOutput:
        validate_string(text, field_name="text", min_length=1, max_length=5000)
        names = [speaker_1_name.strip(), speaker_2_name.strip()]
        for name in names:
            if not name or any(c in name for c in ":()"):
                raise ValueError("Speaker names must not be empty or contain ':', '(' or ')'.")
        if re.fullmatch(re.escape(names[0]), names[1], re.IGNORECASE):
            raise ValueError("The two speaker names must be different.")
        parts = _parse_gemini_dialog(text, names, [speaker_1_style.strip(), speaker_2_style.strip()])
        voices = [
            _gemini_tts_voice_id(speaker_1_language, "speaker_1_language"),
            _gemini_tts_voice_id(speaker_2_language, "speaker_2_language"),
        ]
        speech_config = GeminiSpeechConfig(
            multiSpeakerVoiceConfig=GeminiMultiSpeakerVoiceConfig(
                speakerVoiceConfigs=[
                    GeminiSpeakerVoiceConfig(speaker=name, voiceConfig=GeminiVoiceConfig(voice=voice))
                    for name, voice in zip(names, voices)
                ]
            )
        )
        return IO.NodeOutput(await _run_gemini_tts(cls, model, parts, speech_config))


class GeminiExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            GeminiNode,
            GeminiNodeV2,
            GeminiNodeV3,
            GeminiImage,
            GeminiImage2,
            GeminiNanoBanana2,
            GeminiNanoBanana2V2,
            GeminiNanoBanana3,
            GeminiNanoBanana3Upscale,
            GeminiNanoBanana3SVG,
            GeminiVideoOmni,
            GeminiVideoOmniV2,
            GeminiInputFiles,
            GeminiDecisionYesNo,
            GeminiDecisionChoice,
            GeminiDecisionPickImage,
            GeminiDecisionScore,
            GeminiTextToSpeech,
            GeminiTextToDialog,
        ]


async def comfy_entrypoint() -> GeminiExtension:
    return GeminiExtension()
