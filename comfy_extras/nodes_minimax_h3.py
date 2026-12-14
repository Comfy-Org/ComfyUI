"""MiniMax H3 nodes: AV latent creation and task conditioning (t2va / fl2va / ref2va).

The H3 packed-DiT consumes, via conditioning:
- Qwen3-VL-32B hidden states with per-token modality tags (from the minimax CLIP)
- keyframe / reference condition latents, re-injected every step (never denoised)

Latents are NestedTensor pairs (video [B,24,T,H/16,W/16], audio [B,32,2,T40]);
sampling runs on the flat pack with any stock sampler (the model handles the
audio stream's shifted schedule internally).
"""

import hashlib
import math
import re
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from tqdm.auto import trange
import comfy.audio

import nodes
import comfy.model_management
import comfy.model_prefetch
import comfy.model_sampling
import comfy.model_state
import comfy.nested_tensor
import comfy.patcher_extension
import comfy.samplers
import comfy.utils
import latent_preview
import node_helpers
from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE, stream_chunks
from comfy.ldm.minimax.vae import IMAGENET_MEAN
from comfy_api.latest import ComfyExtension, io
from comfy_api.latest._io import _DynamicGroup
from comfy_extras.nodes_model_merging import ModelMergeBlocks

CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
REF_IMAGE_SHORT_EDGE = 2048
FPS = 24
AUDIO_LATENT_FPS = 40
# latents a streamed decode reads past its frames to match the full decode
VIDEO_DECODE_LOOKAHEAD = 2
AUDIO_DECODE_CONTEXT = 24

IMAGE_SIZE = 2048
# MiniMax-H3-Image edit references: Qwen sees them at a 1024 short edge, the VAE within a 1024-2048 short edge
IMAGE_REF_SHORT_EDGE = 1024
IMAGE_REF_VAE_MAX_SHORT_EDGE = 2048

PH3_IMAGE_SIZE = 2912
PH3_IMAGE_VISION_PIXELS = 1000000
PH3_IMAGE_EDIT = "Edit <Picture 1>. {}"
# an edit brief from the upsampler, or an instruction that already names the picture to edit, is encoded as it is
PH3_IMAGE_EDIT_VERBATIM = re.compile(r"\s*(Edit <Picture \d+>|subject_definitions:)")


def align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    frame_count = align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def adapt_canvas(width, height):
    """768-short-edge canvas with 768*1344 area cap, per-axis round to 32."""
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _resize(image, width, height, crop):
    # image [B, H, W, C] -> [B, height, width, 3]
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _encode_ref_audio(audio_vae, audio):
    waveform = audio["waveform"]  # [B, C, L]
    sr = audio["sample_rate"]
    vae_sr = getattr(audio_vae, "audio_sample_rate", 32000)
    if sr != vae_sr:
        waveform = comfy.audio.resample(waveform, sr, vae_sr)
    z = audio_vae.encode(waveform[:1].movedim(1, -1))  # [1, 32, 2, T]
    return z, z.shape[-1]


def _av_latent(width, height, latent_t, audio_t, batch_size=1):
    video = torch.zeros([batch_size, 24, latent_t, height // 16, width // 16],
                        device=comfy.model_management.intermediate_device())
    audio = torch.zeros([batch_size, 32, 2, audio_t],
                        device=comfy.model_management.intermediate_device())
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def _empty_av_latent(width, height, length, batch_size=1):
    frame_count, latent_t, audio_t = temporal_shape(length)
    return _av_latent(width, height, latent_t, audio_t, batch_size), frame_count


class EmptyMiniMaxH3LatentAV(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="EmptyMiniMaxH3LatentAV",
            display_name="Empty MiniMax H3 AV Latent",
            category="model/latent/minimax",
            description="Joint video+audio latent for MiniMax H3. Duration snaps to the model's 17k+5 frame grid at 24 fps.",
            inputs=[
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps, snapped up to the model's 17k+5 grid (124 = ~5s; trained range is ~124-362, longer is untested)"),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, width, height, length) -> io.NodeOutput:
        latent, _ = _empty_av_latent(width, height, length)
        return io.NodeOutput(latent)


class MiniMaxH3ImageToVideo(io.ComfyNode):
    """t2va and fl2va: prompt (+ optional first/last keyframes) -> conditioning + AV latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ImageToVideo",
            display_name="MiniMax H3 Image to Video",
            category="model/conditioning/minimax",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae"),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps, snapped up to the model's 17k+5 grid (124 = ~5s; trained range is ~124-362, longer is untested)"),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length,
                first_frame=None, last_frame=None) -> io.NodeOutput:
        latent, frame_count = _empty_av_latent(width, height, length)

        images = []
        keyframes = []
        if first_frame is not None:
            # geometry anchor: plain stretch to canvas
            img = _resize(first_frame[:1], width, height, "disabled")
            images.append(img)
            keyframes.append({"resolved_frame_index": 0, "image": img})
        if last_frame is not None:
            # follower: aspect-preserving cover-crop
            img = _resize(last_frame[:1], width, height, "center")
            images.append(img)
            keyframes.append({"resolved_frame_index": frame_count - 1, "image": img})

        tokens = clip.tokenize(prompt, images=images)
        cond = clip.encode_from_tokens_scheduled(tokens)

        if keyframes:
            for kf in keyframes:
                kf["latent"] = vae.encode(kf.pop("image"))
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})
        return io.NodeOutput(cond, latent)


class MiniMaxH3AddGuide(io.ComfyNode):
    """Anchor image and/or audio guides at an arbitrary pixel frame of the target video."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3AddGuide",
            display_name="Add Guide for MiniMax H3",
            category="model/conditioning/minimax",
            description="Anchor an image, a short clip, audio, or a clip with its soundtrack at any frame of a MiniMax H3 video. Chain several nodes to anchor several frames.",
            inputs=[
                io.Conditioning.Input("positive"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE, needed when an image is connected."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE, needed when an audio is connected."),
                io.Latent.Input("latent"),
                io.Image.Input("image", optional=True, tooltip="Image or video frames to anchor. Multi-frame batches are anchored as a clip and cropped down to the model's valid clip lengths: 5, 22, 39... (17k + 5) frames. Batches shorter than 5 frames use only the first image."),
                io.Audio.Input("audio", optional=True,
                               tooltip="Soundtrack to anchor starting at the same frame index, cropped to the video's remaining duration."),
                io.Int.Input("frame_idx", default=0, min=-9999, max=9999,
                             tooltip="Frame index to anchor the image or the clip's first frame at. Negative values are counted from the end of the video."),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, positive, latent, frame_idx, vae=None, audio_vae=None, image=None, audio=None) -> io.NodeOutput:
        samples = latent["samples"]
        if not samples.is_nested or len(samples.tensors) != 2 or samples.tensors[0].ndim != 5 or samples.tensors[0].shape[1] != 24:
            raise ValueError("MiniMaxH3AddGuide expects a MiniMax H3 AV latent")
        if image is None and audio is None:
            raise ValueError("MiniMaxH3AddGuide needs an image or an audio to anchor")
        video = samples.tensors[0]
        height = video.shape[3] * 16
        width = video.shape[4] * 16
        frame_count = sum(FRAME_PER_TOKEN[k % 5] for k in range(video.shape[2]))

        guide_frames = 1
        if image is not None:
            if vae is None:
                raise ValueError("anchoring guide frames needs the vae input")
            guide_frames = image.shape[0]
            if guide_frames < 5:
                guide_frames = 1
            else:
                while guide_frames % 17 != 5:
                    guide_frames -= 1

        resolved_frame_index = frame_idx if frame_idx >= 0 else frame_count + frame_idx
        if resolved_frame_index < 0 or resolved_frame_index + guide_frames > frame_count:
            if guide_frames == 1:
                raise ValueError("frame_idx {} is outside the video's {} frames".format(frame_idx, frame_count))
            raise ValueError("a {} frame guide clip at frame_idx {} does not fit in the video's {} frames".format(
                guide_frames, frame_idx, frame_count))

        keyframe = {"resolved_frame_index": resolved_frame_index}
        if image is not None:
            frames = _resize(image[:guide_frames], width, height, "center")
            keyframe["latent"] = vae.encode(frames)

        if audio is not None:
            if audio_vae is None:
                raise ValueError("anchoring guide audio needs the audio_vae input")
            audio_latent, audio_rt = _encode_ref_audio(audio_vae, audio)
            # the streams share one time axis: FRAME_RESCALE per pixel frame, 1.0 per audio latent frame
            max_rt = math.floor(samples.tensors[1].shape[-1] - FRAME_RESCALE * resolved_frame_index)
            if max_rt < 1:
                raise ValueError("frame_idx {} is past the end of the video's audio track".format(frame_idx))
            if audio_rt > max_rt:
                audio_latent = audio_latent[..., :max_rt].clone()
            keyframe["audio_latent"] = audio_latent

        keyframes = list(positive[0][1].get("minimax_keyframes", []))
        keyframes.append(keyframe)
        positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
        return io.NodeOutput(positive)


class MiniMaxH3ReferenceToVideo(io.ComfyNode):
    """ref2va: prompt + reference images / videos / audio -> conditioning + AV latent.

    References enter the presentation in fixed order: images, then videos (each
    soundtrack's <Audio j> label right before its <Video k>), then standalone
    audio. Ordinals are 1-based per type, so the prompt refers to them as
    <Picture i> / <Video k> / <Audio j>.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ReferenceToVideo",
            description="<Picture i> / <Video k> / <Audio j> reference conditioning for MiniMax H3. Use the same tags when prompting.",
            display_name="MiniMax H3 Reference to Video",
            category="model/conditioning/minimax",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="Video VAE. Without it reference images/videos only condition the text encoder."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Audio VAE. Without it reference audio only conditions the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=1344, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=768, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip="Frame count at 24 fps, (124 = ~5s, trained range is ~124-362)"),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match",
                    tooltip="Reference image sizing. 'match' scales each ref (down only, keeping aspect) to the generation's pixel area; 'max' uses the reference pipeline's 2048px short edge for best identity fidelity. Reference tokens ride through every sampling step, so 'max' can be several times slower."),
                io.Autogrow.Input("ref_images", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_image", tooltip="Reference image (downscaled to 2048 short edge if larger, never upscaled)"),
                        prefix="ref_image_", min=0, max=9)),
                io.Autogrow.Input("ref_videos", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Image.Input("ref_video", tooltip="Reference video frames at 24 fps (2-15s)"),
                        prefix="ref_video_", min=0, max=3)),
                io.Autogrow.Input("ref_video_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_video_audio", tooltip="Soundtrack of the same-numbered reference video"),
                        prefix="ref_video_audio_", min=0, max=3)),
                io.Autogrow.Input("ref_audios", optional=True,
                    template=io.Autogrow.TemplatePrefix(
                        input=io.Audio.Input("ref_audio", tooltip="Standalone reference audio"),
                        prefix="ref_audio_", min=0, max=3)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None) -> io.NodeOutput:
        latent, frame_count = _empty_av_latent(width, height, length)

        ref_items = []   # for the tokenizer presentation, in request order
        ref_blocks = []  # for the DiT payload, same order

        for img in (ref_images or {}).values():
            if img is None:
                continue
            h, w = img.shape[1], img.shape[2]
            if ref_image_size == "match":
                # aspect-preserving scale (down only) to the generation's pixel area
                scale = min(1.0, math.sqrt((width * height) / (w * h)))
            else:
                scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
            tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            resized = _resize(img[:1], tw, th, "disabled")
            ref_items.append({"type": "image", "data": resized})
            if vae is not None:
                z = vae.encode(resized)
                ref_blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16, "latent": z})

        ref_video_audios = ref_video_audios or {}
        for name, video_frames in (ref_videos or {}).items():
            if video_frames is None:
                continue
            # index-paired soundtrack: ref_video_audio_N belongs to ref_video_N
            soundtrack = ref_video_audios.get("ref_video_audio_" + name.rsplit("_", 1)[-1])
            vh, vw = video_frames.shape[1], video_frames.shape[2]
            cw, ch = adapt_canvas(vw, vh)
            if vw * vh < cw * ch:
                cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
                ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            frames = _resize(video_frames, cw, ch, "disabled")
            if frames.shape[0] > frame_count:
                frames = frames[:frame_count]
            n = frames.shape[0]
            if n < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames (~0.2s at 24 fps)")
            while n % 17 != 5:
                n -= 1
            frames = frames[:n]
            if soundtrack is not None:
                # the soundtrack gets its own <Audio j> label, emitted before <Video k>
                ref_items.append({"type": "audio"})
            # Qwen sees the video at 2 fps with timestamps
            sample_idx = list(range(0, frames.shape[0], FPS // 2))
            qwen_frames = frames[sample_idx]
            ref_items.append({"type": "video", "data": qwen_frames,
                              "timestamps": [i / 2.0 for i in range(len(sample_idx))]})
            if vae is None:
                continue
            z = vae.encode(frames)
            audio_latent, ref_audio_t = (None, 0)
            if soundtrack is not None and audio_vae is not None:
                audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
            ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                               "latent_t": z.shape[2], "latent_h": ch // 16, "latent_w": cw // 16,
                               "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})

        for audio in (ref_audios or {}).values():
            if audio is None:
                continue
            ref_items.append({"type": "audio"})
            if audio_vae is not None:
                audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
                ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t, "audio_latent": audio_latent})

        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
        return io.NodeOutput(cond, latent)


class ModelMergeMiniMaxH3(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        prefixes = [
            "video_patch_proj.", "audio_patch_proj.", "condition_proj.", "time_embedder.",
            *(f"token_refiner.blocks.{i}." for i in range(2)),
            "token_refiner.final_norm.",
            *(f"blocks.{i}." for i in range(50)),
            "final_layer.norm.", "final_layer.adaln_proj.", "final_layer.video_out.", "final_layer.audio_out.",
        ]
        return io.Schema(
            node_id="ModelMergeMiniMaxH3",
            display_name="Model Merge MiniMax H3",
            category="model/merging/model specific",
            description="Merge two compatible MiniMax H3 models by component. Each ratio is the share of model1. Buffers are kept from model1.",
            inputs=[
                io.Model.Input("model1"),
                io.Model.Input("model2"),
                *[io.Float.Input(prefix, default=1.0, min=0.0, max=1.0, step=0.01) for prefix in prefixes],
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model1, model2, **ratios) -> io.NodeOutput:
        return io.NodeOutput(*ModelMergeBlocks().merge(model1, model2, **ratios))


class MiniMaxH3SigmaShift(io.ComfyNode):
    """Set the video/audio flow shifts coherently.

    The video shift drives the sampler's sigma schedule (ModelSamplingAV); both
    values are also handed to the DiT, which inverts the video schedule to the
    shared base grid and derives the audio schedule from it.
    """

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3SigmaShift",
            description="Set the video/audio flow shifts.",
            display_name="ModelSamplingMiniMaxH3",
            search_aliases=["sigma shift", "minimax shift"],
            category="model/patch/minimax",
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("shift_video", default=12.0, min=0.01, max=100.0, step=0.01),
                io.Float.Input("shift_audio", default=3.0, min=0.01, max=100.0, step=0.01),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, shift_video, shift_audio) -> io.NodeOutput:
        m = model.clone()

        class ModelSamplingAdvanced(comfy.model_sampling.ModelSamplingAV, comfy.model_sampling.CONST):
            pass

        original = m.get_model_object("model_sampling")
        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=shift_video, audio_shift=shift_audio)
        if hasattr(original, "noise_scale"):
            model_sampling.set_noise_scale(original.noise_scale)
        m.add_object_patch("model_sampling", model_sampling)

        to = m.model_options["transformer_options"] = m.model_options.get("transformer_options", {}).copy()
        to["minimax_h3_sigma_shift_video"] = shift_video
        to["minimax_h3_sigma_shift_audio"] = shift_audio
        return io.NodeOutput(m)


class MiniMaxH3FunControlPatch:
    def __init__(self, model_patch, vae, control_video, mask, source_video, strength, sigma_start, sigma_end):
        self.model_patch = model_patch
        self.vae = vae
        self.control_video = control_video
        self.mask = mask
        self.source_video = source_video
        self.strength = strength
        self.sigma_start = sigma_start
        self.sigma_end = sigma_end
        self.control_latent = None
        self.control_latent_shape = None
        self.control_stream = None
        self.pristine_stream = None
        self.active = False

    def _fit_frames(self, frames, frame_count, width, height):
        indices = torch.arange(frame_count, device=frames.device).clamp(max=frames.shape[0] - 1)
        return comfy.utils.common_upscale(frames[indices], width, height, "bilinear", "center")

    def _encode(self, frames, target_shape):
        latent = self.vae.encode(frames.movedim(1, -1)).to(torch.float32)
        if tuple(latent.shape) != target_shape:
            raise ValueError("MiniMax H3 Fun VAE output shape {} does not match the target {}".format(tuple(latent.shape), target_shape))
        return latent

    def prepare_control_latent(self, target_shape):
        target_shape = tuple(target_shape)
        if self.control_latent is not None and self.control_latent_shape == target_shape:
            return

        latent_frames, latent_height, latent_width = target_shape[2:]
        frame_count = max((latent_frames - 2) // 5, 0) * 17 + 5
        spatial_compression = self.vae.spacial_compression_encode()
        width = latent_width * spatial_compression
        height = latent_height * spatial_compression
        loaded_models = comfy.model_management.loaded_models(only_currently_used=True)

        try:
            hint = None
            if self.control_video is not None:
                frames = self._fit_frames(self.control_video, frame_count, width, height)
                hint = self._encode(frames, target_shape)

            if self.mask is not None:
                mask = (self.mask.reshape(-1, 1, self.mask.shape[-2], self.mask.shape[-1]) > 0.5).to(torch.float32)
                indices = torch.arange(frame_count, device=mask.device).clamp(max=mask.shape[0] - 1)
                mask = comfy.utils.common_upscale(mask[indices], width, height, "bilinear", "center")
                visibility = 1.0 - (mask > 0.5).to(torch.float32)
                if self.source_video is None:
                    source = torch.zeros(frame_count, 3, height, width, dtype=visibility.dtype, device=visibility.device)
                else:
                    source = self._fit_frames(self.source_video, frame_count, width, height)
                visibility = visibility.to(source.device)
                masked = source * visibility
                if self.model_patch.model.inpaint_post_norm:
                    # the pixel the VAE normalizes to zero, i.e. holes at mid-gray instead of black
                    masked += (1.0 - visibility) * torch.tensor(IMAGENET_MEAN, dtype=source.dtype, device=source.device).view(1, 3, 1, 1)
                masked_latent = self._encode(masked, target_shape)
                if hint is None:
                    hint = torch.zeros_like(masked_latent)
                visibility_latent = F.interpolate(
                    visibility.squeeze(1)[None, None], size=(latent_frames, latent_height, latent_width),
                    mode="trilinear", align_corners=False)
                hint = torch.cat([hint, visibility_latent.to(hint.device), masked_latent.to(hint.device)], dim=1)
        finally:
            comfy.model_management.load_models_gpu(loaded_models)

        self.control_latent = hint
        self.control_latent_shape = target_shape

    def diffusion_model_wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        if "minimax_h3_stream" in transformer_options:
            raise ValueError("MiniMax H3 Fun ControlNet doesn't work with Sampler MiniMax H3 Streaming.")
        sigmas = transformer_options.get("sigmas")
        sigma = float(sigmas[0]) if sigmas is not None else float(timestep.flatten()[0]) / 1000.0
        self.active = self.sigma_end <= sigma <= self.sigma_start
        self.control_stream = None
        if self.active:
            with comfy.model_prefetch.pause_malloc_graph():
                self.prepare_control_latent(x[0].shape)
        try:
            return executor(x, timestep, context, transformer_options, **kwargs)
        finally:
            self.control_stream = None
            self.pristine_stream = None

    def before_block(self, block_index, args):
        if not self.active or block_index != self.model_patch.model.injection_layers[0]:
            return
        # stash only: control weight loads here would clobber the base block's freshly staged weights
        self.pristine_stream = args["img"].clone()

    def after_block(self, block_index, args, out):
        if not self.active:
            return out
        control_index = self.model_patch.model.injection_layers.index(block_index)
        if control_index == 0:
            self.control_latent = self.control_latent.to(out["img"].device)
            self.control_stream = self.model_patch.model.init_stream(
                self.pristine_stream, self.control_latent, args["layout"], args["t_emb"])
            self.pristine_stream = None
        self.control_stream, skip = self.model_patch.model.step(
            control_index, self.control_stream, args["t_emb"], args["mod_segments"], args["rope_freqs"],
            transformer_options=args["transformer_options"])
        skip[args["layout"].audio_pos.to(skip.device)] = 0
        out["img"].add_(skip, alpha=self.strength)
        return out

    def to(self, device_or_dtype):
        if isinstance(device_or_dtype, torch.device):
            if self.control_latent is not None:
                self.control_latent = self.control_latent.to(device_or_dtype)
            self.control_stream = None
        return self

    def cleanup(self):
        self.control_latent = None
        self.control_latent_shape = None
        self.control_stream = None
        self.pristine_stream = None
        self.active = False

    def models(self):
        return [self.model_patch]

    def register(self, model):
        model.add_wrapper(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, self.diffusion_model_wrapper)
        for block_index in self.model_patch.model.injection_layers:
            blocks_replace = model.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
            previous = blocks_replace.get(("double_block", block_index))
            model.set_model_patch_replace(
                MiniMaxH3FunControlBlockPatch(self, block_index, previous), "dit", "double_block", block_index)


class MiniMaxH3FunControlBlockPatch:
    def __init__(self, control_patch, block_index, previous):
        self.control_patch = control_patch
        self.block_index = block_index
        self.previous = previous

    def __call__(self, args, extra_args):
        # Control state must stay outside the base block's allocation scope.
        with comfy.model_prefetch.pause_malloc_graph():
            self.control_patch.before_block(self.block_index, args)
        if self.previous is None:
            out = extra_args["original_block"](args)
        else:
            out = self.previous(args, extra_args)
        with comfy.model_prefetch.pause_malloc_graph():
            return self.control_patch.after_block(self.block_index, args, out)

    def to(self, device_or_dtype):
        self.control_patch.to(device_or_dtype)
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def cleanup(self):
        self.control_patch.cleanup()
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()

    def models(self):
        models = self.control_patch.models()
        if hasattr(self.previous, "models"):
            models += self.previous.models()
        return models


class MiniMaxH3FunControlNetApply(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3FunControlNetApply",
            description="Apply a MiniMax H3 Fun ControlNet to a text-to-video model as a model patch.",
            display_name="Apply MiniMax H3 Fun ControlNet",
            search_aliases=["minimax controlnet", "h3 controlnet", "video inpaint controlnet"],
            category="model/patch/minimax",
            inputs=[
                io.Model.Input("model"),
                io.ModelPatch.Input("model_patch"),
                io.Vae.Input("vae"),
                io.Float.Input("strength", default=1.0, min=0.0, max=10.0, step=0.01),
                io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.001, advanced=True),
                io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.001, advanced=True),
                io.Image.Input("control_video", optional=True),
                io.Mask.Input("mask", optional=True, tooltip="1 marks the regions to regenerate."),
                io.Image.Input("source_video", optional=True, tooltip="Video behind the mask; only read when a mask is given."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, model_patch, vae, strength, start_percent, end_percent,
                control_video=None, mask=None, source_video=None) -> io.NodeOutput:
        if strength == 0 or (control_video is None and mask is None):
            return io.NodeOutput(model)

        model_patched = model.clone()
        model_sampling = model.get_model_object("model_sampling")
        patch = MiniMaxH3FunControlPatch(
            model_patch,
            vae,
            control_video[..., :3].movedim(-1, 1) if control_video is not None else None,
            mask,
            source_video[..., :3].movedim(-1, 1) if mask is not None and source_video is not None else None,
            strength,
            float(model_sampling.percent_to_sigma(start_percent)),
            float(model_sampling.percent_to_sigma(end_percent)),
        )
        patch.register(model_patched)
        return io.NodeOutput(model_patched)


class MiniMaxH3LatentUpscaleWithModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3LatentUpscaleWithModel",
            display_name="MiniMax H3 Latent Upscale With Model",
            category="model/latent/minimax",
            description="Resizes the video of a MiniMax H3 latent with a latent upscale model; audio passes through unchanged.",
            inputs=[
                io.LatentUpscaleModel.Input("model"),
                io.Latent.Input("samples"),
                io.Int.Input("width", default=2560, min=32, max=nodes.MAX_RESOLUTION, step=32),
                io.Int.Input("height", default=1440, min=32, max=nodes.MAX_RESOLUTION, step=32),
            ],
            outputs=[io.Latent.Output()],
        )

    @classmethod
    def execute(cls, model, samples, width, height) -> io.NodeOutput:
        latents = samples["samples"]
        video = latents.tensors[0] if latents.is_nested else latents
        size = (video.shape[2], height // 16, width // 16)
        if size == tuple(video.shape[2:]):
            return io.NodeOutput(samples)
        comfy.model_management.load_models_gpu([model], memory_required=model.model.memory_required(video.shape, size))
        upscaled = model.model(video.to(device=model.load_device, dtype=model.model_dtype()), size)
        upscaled = upscaled.to(device=comfy.model_management.intermediate_device(), dtype=video.dtype)
        out = samples.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor((upscaled, latents.tensors[1])) if latents.is_nested else upscaled
        out.pop("noise_mask", None)
        return io.NodeOutput(out)


def _size_within_area(width, height, pixels):
    """Aspect-preserving scale (down only) to `pixels`, rounded to the canvas grid."""
    scale = min(1.0, math.sqrt(pixels / (width * height)))
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


def _size_short_edge(width, height, low, high):
    """Aspect-preserving scale putting the short edge inside [low, high], rounded to the canvas grid."""
    scale = min(max(min(width, height), low), high) / min(width, height)
    return tuple(max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE) for side in (width, height))


def _resize_to(image, size):
    # lanczos round-trips through 8 bit: an image already at its size stays untouched
    if (image.shape[2], image.shape[1]) == size:
        return image[..., :3]
    return _resize(image, size[0], size[1], "disabled")


def _image_refs(images, vae, vision_size, vae_size):
    """Reference slots in order (image_1 is the image to edit) -> the pictures, their Qwen copies and, with a VAE,
    the DiT reference blocks.

    vision_size / vae_size map an image's (width, height) to the size each consumer sees.
    """
    names = sorted(images or {}, key=lambda name: int(name.rsplit("_", 1)[-1]))
    images = [images[name][:1] for name in names if images[name] is not None]
    vision_images = []
    refs = []
    for image in images:
        size = (image.shape[2], image.shape[1])
        vision_images.append(_resize_to(image, vision_size(*size)))
        if vae is not None:
            z = vae.encode(_resize_to(image, vae_size(*size)))
            refs.append({"kind": "image", "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z})
    return images, vision_images, refs


class MiniMaxH3ImageConditioning(io.ComfyNode):
    """MiniMax-H3-Image text-to-image and editing: prompt + reference images -> conditioning + image latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3ImageConditioning",
            display_name="MiniMax H3 Image Conditioning",
            category="model/conditioning/minimax",
            description="Text-to-image, or with images an edit guided by them. The prompt refers to them as <Picture 1>, <Picture 2>, ...",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="The MiniMax-H3-Image VAE. With it the pictures are also anchored as reference latents, without it they only condition the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                io.Int.Input("width", default=0, min=0, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 uses the width of image_1 after its reference scaling, or 2048 without images. The model is tuned for 2048x2048 pixels of area"),
                io.Int.Input("height", default=0, min=0, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 uses the height of image_1 after its reference scaling, or 2048 without images."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplatePrefix(
                    input=io.Image.Input("image", tooltip="Reference picture, <Picture n> in the prompt; image_1 is the picture to edit."), prefix="image_", min=0, max=100)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, vae=None, images=None) -> io.NodeOutput:
        vae_size = lambda w, h: _size_short_edge(w, h, IMAGE_REF_SHORT_EDGE, IMAGE_REF_VAE_MAX_SHORT_EDGE)
        images, vision_images, refs = _image_refs(images, vae, lambda w, h: _size_short_edge(w, h, IMAGE_REF_SHORT_EDGE, IMAGE_REF_SHORT_EDGE), vae_size)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision_images, picture_label="Picture %d: "))
        if refs:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": refs})
        if not (width and height):
            size = vae_size(images[0].shape[2], images[0].shape[1]) if images else (IMAGE_SIZE, IMAGE_SIZE)
            width, height = width or size[0], height or size[1]
        latent = torch.zeros([1, 24, 1, height // 16, width // 16], device=comfy.model_management.intermediate_device())
        return io.NodeOutput(cond, {"samples": latent})


class PH3ImageConditioning(io.ComfyNode):
    """p-h3-image text-to-image and editing: prompt + images -> conditioning + image latent."""

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="PH3ImageConditioning",
            display_name="p-h3-image Conditioning",
            category="model/conditioning/minimax",
            description="Text-to-image, or with images an edit of image_1 with the others as references. The prompt refers to them as <Picture 1>, <Picture 2>, ... The model needs ModelSamplingMiniMaxH3 at 1.0/1.0.",
            inputs=[
                io.Clip.Input("clip"),
                io.Vae.Input("vae", optional=True, tooltip="The p-h3-image VAE. With it the pictures are also anchored as reference latents, without it they only condition the text encoder."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True,
                                tooltip="With images a short instruction gets \"Edit <Picture 1>. \" in front; an instruction that starts with \"Edit <Picture\" and an edit brief from the prompt upsampler are used as they are."),
                io.Int.Input("width", default=0, min=0, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 uses the width of image_1 after scaling, or 2912 without images."),
                io.Int.Input("height", default=0, min=0, max=nodes.MAX_RESOLUTION, step=CANVAS_MULTIPLE,
                             tooltip="0 uses the height of image_1 after scaling, or 2912 without images."),
                io.Autogrow.Input("images", optional=True, template=io.Autogrow.TemplateNames(
                    io.Image.Input("image"), names=["image_{}".format(i) for i in range(1, 10)], min=0)),
            ],
            outputs=[io.Conditioning.Output(display_name="positive"), io.Latent.Output()],
        )

    @classmethod
    def execute(cls, clip, prompt, width, height, vae=None, images=None) -> io.NodeOutput:
        area = (width * height) or PH3_IMAGE_SIZE ** 2
        vae_size = lambda w, h: _size_within_area(w, h, area)
        images, vision_images, refs = _image_refs(images, vae, lambda w, h: _size_within_area(w, h, PH3_IMAGE_VISION_PIXELS), vae_size)
        if images:
            prompt = prompt.strip() if PH3_IMAGE_EDIT_VERBATIM.match(prompt) else PH3_IMAGE_EDIT.format(prompt)
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision_images))
        if refs:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": refs})
        size = vae_size(images[0].shape[2], images[0].shape[1]) if images else (PH3_IMAGE_SIZE, PH3_IMAGE_SIZE)
        latent_width = width or size[0]
        latent_height = height or size[1]
        # a still image, with the two audio latents it spans
        return io.NodeOutput(cond, _av_latent(latent_width, latent_height, 1, 2))


class MiniMaxH3MotionPrompts(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MotionPrompts",
            display_name="MiniMax H3 Motion Prompts",
            category="model/conditioning/minimax",
            description="Motion prompts for streaming H3 models (SenseNova-Realita). The rows play in order under the global prompt, "
                        "each for its frames from the start of the sampler call, and the last one runs to the end. A call whose first prompt is "
                        "the one playing continues it. Sample with MiniMax H3 Stream Sampler.",
            inputs=[
                io.Conditioning.Input("positive", tooltip="Global prompt with the reference image: character, scene and voice."),
                io.Clip.Input("clip"),
                _DynamicGroup.Input("motion_prompts", template=[
                    io.String.Input("prompt", multiline=True, dynamic_prompts=True),
                    io.Int.Input("frames", default=85, min=17, max=3600, step=17,
                                 tooltip="Frames this prompt plays. Switches land on 17-frame chunks (85 = ~3.5 s at 24 fps). Ignored on the last row, which runs to the end."),
                ], min=1, max=20, group_name="Motion prompt"),
            ],
            outputs=[io.Conditioning.Output(display_name="positive")],
        )

    @classmethod
    def execute(cls, positive, clip, motion_prompts: list[dict]) -> io.NodeOutput:
        prompts, start = [], 0
        for row in motion_prompts:
            if row["prompt"] is None:
                continue
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(row["prompt"]))
            prompts.append({"cross_attn": cond[0][0], "tags": cond[0][1].get("minimax_token_tags"), "start": start,
                            "key": hashlib.sha256(row["prompt"].encode()).hexdigest()})
            start += row["frames"] // 17
        return io.NodeOutput(node_helpers.conditioning_set_values(positive, {"minimax_motion_prompts": prompts}))


def sample_minimax_h3_streaming(model, x, sigmas, extra_args, callback, disable, state, first, stop, sampler):
    """Sample chunks [first, stop), committing each to the stream's K/V history."""
    guider = model.inner_model
    base = guider.inner_model
    video_shape, audio_shape = base.latent_shapes
    chunks = stream_chunks(video_shape[2], audio_shape[-1])
    # the history is a writable model that dynamic VRAM pages like weights
    history = base.stream_history(guider.conds)
    stored = state.patcher.model.state_dict() if state.tensors is None else state.tensors
    if stored and {k: v.shape for k, v in stored.items()} != {k: v.shape for k, v in history.state_dict().items()}:
        raise ValueError("This model state holds a stream of another resolution or guider.")
    history = state.load(history, x.device)
    caches, call_model = base.stream_caches(guider.conds, history, state.metadata.get("branches", [{}] * len(history.branches)), first)
    # the call's prompt and reference K/V, released when the node ends
    call_state = comfy.model_state.ModelState()
    call_state.load(call_model, x.device)
    comfy.model_management.register_ephemeral_model(call_state)
    transformer_options = extra_args["model_options"].setdefault("transformer_options", {})
    # not a dict: calc_cond_batch rebuilds nested dicts of transformer_options on every call
    stream = SimpleNamespace(chunk=0, commit=False)
    transformer_options["minimax_h3_stream"] = stream
    seed = extra_args["seed"]
    s_in = x.new_ones([x.shape[0]])
    steps = len(sigmas) - 1
    try:
        for c in trange(first, stop, disable=disable):
            f0, f1, a0, a1 = chunks[c]
            video_mask = torch.zeros(video_shape, dtype=torch.bool, device=x.device)
            video_mask[:, :, f0:f1] = True
            audio_mask = torch.zeros(audio_shape, dtype=torch.bool, device=x.device)
            audio_mask[..., a0:a1] = True
            chunk_mask = comfy.utils.pack_latents([video_mask, audio_mask])[0]
            stream.chunk = c
            stream.commit = False

            def chunk_callback(i, denoised, chunk_x, total_steps):
                if callback is not None:
                    callback({"x": torch.where(chunk_mask, chunk_x, x), "i": ((c - first) * steps + i) // (stop - first), "denoised": torch.where(chunk_mask, denoised, x)})

            # a seed per chunk, so a stream sampled over several calls matches one call
            samples = sampler.sample(guider, sigmas, dict(extra_args, seed=seed + c), chunk_callback, model.noise, model.latent_image, extra_args.get("denoise_mask"), disable_pbar=True)
            x = torch.where(chunk_mask, samples, x)
            if c + 1 < len(chunks):
                stream.commit = True
                model(x, 0 * s_in, **extra_args)
    finally:
        transformer_options.pop("minimax_h3_stream", None)
    state.metadata["branches"] = [cache.record(stop - 1) for cache in caches]
    return x


class MiniMaxH3StreamSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3StreamSampler",
            display_name="MiniMax H3 Stream Sampler",
            category="model/sampling/custom",
            description="Block-causal chunk sampler for streaming H3 models (SenseNova-Realita): the sampler runs every 17-frame chunk through all sigmas, "
                        "then a clean pass caches it for the chunks after it. A model state continues the stream, in a loop or from a saved state, and every "
                        "call's frames and audio continue the previous call's exactly. Realita: lcm, simple 4 steps, ModelSamplingMiniMaxH3 5 / 3, cfg 1.",
            inputs=[
                io.Noise.Input("noise"),
                io.Guider.Input("guider"),
                io.Sigmas.Input("sigmas"),
                io.Latent.Input("latent_image", tooltip="The whole stream: its length is where the stream ends."),
                io.Int.Input("frames", default=0, min=0, max=3600, step=17,
                             tooltip="Frames this call adds, 17 per chunk; 0 runs to the end of the latent. A chunk's last frames decode from the next chunk's first latents, so a call samples one chunk past its frames."),
                io.ModelState.Input("model_state", optional=True, tooltip="Continues the stream this state holds in place, so it can't be continued twice; continue from a saved state to rerun from the same point."),
                io.Vae.Input("vae", optional=True, tooltip="Decodes this call's frames."),
                io.Vae.Input("audio_vae", optional=True, tooltip="Decodes this call's audio."),
                io.Sampler.Input("sampler", optional=True, tooltip="Runs every chunk through the sigmas, with the noise seed plus the chunk index as its seed. "
                                                                   "Defaults to lcm, what Realita uses."),
            ],
            outputs=[
                io.Latent.Output(display_name="latent", tooltip="The latent of this call's frames."),
                io.Image.Output(display_name="images"),
                io.Audio.Output(display_name="audio"),
                io.ModelState.Output(display_name="model_state", tooltip="The stream so far, for the next call; save it to continue later."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
        )

    @classmethod
    def execute(cls, noise, guider, sigmas, latent_image, frames, model_state=None, vae=None, audio_vae=None, sampler=None) -> io.NodeOutput:
        video_shape, audio_shape = [t.shape for t in latent_image["samples"].unbind()]
        chunks = stream_chunks(video_shape[2], audio_shape[-1])
        frame_starts = [f0 for f0, _, _, _ in chunks] + [video_shape[2]]
        audio_starts = [a0 for _, _, a0, _ in chunks] + [audio_shape[-1]]
        # the stream state is too large to copy per call
        state = comfy.model_state.ModelState() if model_state is None else model_state.take()
        dynprompt = cls.hidden.dynprompt
        if not any(value == [cls.hidden.unique_id, 3] for node_id in dynprompt.all_node_ids() for value in dynprompt.get_node(node_id)["inputs"].values()):
            comfy.model_management.register_ephemeral_model(state)
        first, emitted = state.metadata.get("chunk", 0), state.metadata.get("emitted", 0)
        if emitted >= len(chunks):
            raise ValueError(f"The stream already ended: this model state holds all {len(chunks)} chunks of the latent.")
        # a call samples one chunk past the frames it emits, or to the end
        stop = len(chunks) if frames == 0 else min(emitted + -(-frames // 17) + 1, len(chunks))
        end = len(chunks) if stop == len(chunks) else stop - 1
        if sampler is None:
            sampler = comfy.samplers.sampler_object("lcm")
        stream_sampler = comfy.samplers.KSAMPLER(sample_minimax_h3_streaming, {"state": state, "first": first, "stop": stop, "sampler": sampler})
        callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1, {})
        samples = guider.sample(noise.generate_noise(latent_image), latent_image["samples"], stream_sampler, sigmas, denoise_mask=latent_image.get("noise_mask"),
                                callback=callback, disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=noise.seed)
        state.metadata["chunk"], state.metadata["emitted"] = stop, end

        # this call's chunks; the two before them come from the state as decode context
        video, audio = samples.to(comfy.model_management.intermediate_device()).unbind()
        video, audio = video[:, :, frame_starts[first]:frame_starts[stop]], audio[..., audio_starts[first]:audio_starts[stop]]
        left = max(emitted - 1, 0)
        f = [s - frame_starts[left] for s in frame_starts]
        a = [s - audio_starts[left] for s in audio_starts]
        # the previous call's decoder overlap saves decoding its last clip again
        carried = vae is not None and state.metadata.get("decode_overlap") == emitted
        state.metadata.pop("decode_overlap", None)
        with state.patcher.model.decode_context(state.patcher.load_device) as (video_context, audio_context, overlap_context):
            if first > left:
                video = torch.cat([video_context.to(video), video], dim=2)
                audio = torch.cat([audio_context[..., :a[first]].to(audio), audio], dim=-1)
            if stop < len(chunks):
                video_context.copy_(video[:, :, f[end - 1]:f[stop]])
                audio_context[..., :a[stop] - a[end - 1]].copy_(audio[..., a[end - 1]:a[stop]])
            overlap = {"frames": overlap_context.to(device=vae.device, dtype=vae.vae_dtype) if carried else None}

        images = decoded_audio = None
        if vae is not None:
            d0 = emitted if carried else left
            images = vae.decode(video[:, :, f[d0]:None if stop == len(chunks) else f[end] + VIDEO_DECODE_LOOKAHEAD], vae_options={"overlap": overlap})
            images = images.reshape(-1, *images.shape[-3:])[17 * (emitted - d0):None if stop == len(chunks) else 17 * (end - d0)]
            if stop < len(chunks) and overlap["frames"] is not None:
                with state.patcher.model.decode_context(state.patcher.load_device) as (_, _, overlap_context):
                    overlap_context.copy_(overlap["frames"])
                state.metadata["decode_overlap"] = end
        if audio_vae is not None:
            l0, l1 = max(a[emitted] - AUDIO_DECODE_CONTEXT, 0), min(a[end] + AUDIO_DECODE_CONTEXT, a[stop])
            waveform = audio_vae.decode(audio[..., l0:l1]).movedim(-1, 1).to(audio.device)
            per_latent = waveform.shape[-1] // (l1 - l0)
            decoded_audio = {"waveform": waveform[..., (a[emitted] - l0) * per_latent:(a[end] - l0) * per_latent],
                             "sample_rate": int(audio_vae.first_stage_model.output_sample_rate)}
        latent = {"samples": comfy.nested_tensor.NestedTensor((video[:, :, f[emitted]:f[end]].clone(), audio[..., a[emitted]:a[end]].clone()))}
        return io.NodeOutput(latent, images, decoded_audio, state)


class MiniMaxH3Extension(ComfyExtension):
    async def get_node_list(self):
        return [
            EmptyMiniMaxH3LatentAV,
            MiniMaxH3ImageToVideo,
            MiniMaxH3AddGuide,
            MiniMaxH3ReferenceToVideo,
            MiniMaxH3MotionPrompts,
            MiniMaxH3StreamSampler,
            ModelMergeMiniMaxH3,
            MiniMaxH3SigmaShift,
            MiniMaxH3FunControlNetApply,
            MiniMaxH3LatentUpscaleWithModel,
            MiniMaxH3ImageConditioning,
            PH3ImageConditioning,
            ]


async def comfy_entrypoint() -> MiniMaxH3Extension:
    return MiniMaxH3Extension()
