import math
import nodes
import node_helpers
import torch
import comfy.model_management
import comfy.utils

from typing_extensions import override
from comfy_api.latest import ComfyExtension, io


class Kandinsky5ImageToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Kandinsky5ImageToVideo",
            category="model/conditioning/kandinsky",
            inputs=[
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Vae.Input("vae"),
                io.Int.Input("width", default=768, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=512, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("length", default=121, min=1, max=nodes.MAX_RESOLUTION, step=4),
                io.Int.Input("batch_size", default=1, min=1, max=4096),
                io.Image.Input("start_image", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent", tooltip="Empty video latent"),
                io.Latent.Output(display_name="cond_latent", tooltip="Clean encoded start images, used to replace the noisy start of the model output latents"),
            ],
        )

    @classmethod
    def execute(cls, positive, negative, vae, width, height, length, batch_size, start_image=None) -> io.NodeOutput:
        latent = torch.zeros([batch_size, 16, ((length - 1) // 4) + 1, height // 8, width // 8], device=comfy.model_management.intermediate_device())
        cond_latent_out = {}
        if start_image is not None:
            start_image = comfy.utils.common_upscale(start_image[:length].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            encoded = vae.encode(start_image[:, :, :, :3])
            cond_latent_out["samples"] = encoded

            mask = torch.ones((1, 1, latent.shape[2], latent.shape[-2], latent.shape[-1]), device=start_image.device, dtype=start_image.dtype)
            mask[:, :, :((start_image.shape[0] - 1) // 4) + 1] = 0.0

            positive = node_helpers.conditioning_set_values(positive, {"time_dim_replace": encoded, "concat_mask": mask})
            negative = node_helpers.conditioning_set_values(negative, {"time_dim_replace": encoded, "concat_mask": mask})

        out_latent = {}
        out_latent["samples"] = latent
        return io.NodeOutput(positive, negative, out_latent, cond_latent_out)


class KandinskyS2VImageToVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyS2VImageToVideo",
            category="model/conditioning/kandinsky",
            description="Conditions one chunk of a Kandinsky S2V talking video on a reference image and speech. For a longer video, pass the chunks generated so far, joined with Batch Latents, as previous_latent: the new chunk continues from the last one and takes the next part of the speech.",
            inputs=[
                io.Conditioning.Input("positive"),
                io.Conditioning.Input("negative"),
                io.Vae.Input("vae"),
                io.Int.Input("width", default=512, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=768, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("length", default=125, min=1, max=nodes.MAX_RESOLUTION, step=4),
                io.Image.Input("reference_image"),
                io.AudioEncoderOutput.Input("audio_encoder_output", optional=True, tooltip="For a partial final chunk, append silence to the audio before encoding so it covers the full chunk. Missing encoded frames otherwise use zero embeddings."),
                io.Latent.Input("previous_latent", optional=True, tooltip="The chunks generated so far, one per batch entry."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent"),
            ],
        )

    @classmethod
    def execute(cls, positive, negative, vae, width, height, length, reference_image, audio_encoder_output=None, previous_latent=None) -> io.NodeOutput:
        latent = torch.zeros([1, 16, ((length - 1) // 4) + 1, height // 8, width // 8], device=comfy.model_management.intermediate_device())
        reference_image = comfy.utils.common_upscale(reference_image[:1].movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        values = {"reference_latents": [vae.encode(reference_image[:, :, :, :3])]}

        frame_offset = 0
        if previous_latent is not None:
            previous = previous_latent["samples"]
            # the model reads the last 30 latent frames generated so far, which may span several short chunks
            tail = previous[-math.ceil(30 / previous.shape[2]):]
            motion = tail.movedim(0, 1).flatten(1, 2)[None, :, -30:]
            values["reference_motion"] = torch.nn.functional.pad(motion, (0, 0, 0, 0, 30 - motion.shape[2], 0))
            frame_offset = previous.shape[0] * ((previous.shape[2] - 1) * 4 + 1)

        positive = node_helpers.conditioning_set_values(positive, values)
        negative = node_helpers.conditioning_set_values(negative, values)

        if audio_encoder_output is not None:
            # 25 speech features per second, one per video frame at 25 fps; past the end of the speech they are zero
            frames = (latent.shape[2] - 1) * 4 + 1
            audio_embed = audio_encoder_output["encoded_audio"][:, frame_offset:frame_offset + frames]
            audio_embed = torch.nn.functional.pad(audio_embed, (0, 0, 0, frames - audio_embed.shape[1]))
            positive = node_helpers.conditioning_set_values(positive, {"audio_embed": audio_embed})
            negative = node_helpers.conditioning_set_values(negative, {"audio_embed": audio_embed * 0.0})

        out_latent = {}
        out_latent["samples"] = latent
        return io.NodeOutput(positive, negative, out_latent)


def adaptive_mean_std_normalization(source, reference, clump_mean_low=0.3, clump_mean_high=0.35, clump_std_low=0.35, clump_std_high=0.5):
    source_mean = source.mean(dim=(1, 3, 4), keepdim=True)  # mean over C, H, W
    source_std = source.std(dim=(1, 3, 4), keepdim=True)    # std over C, H, W

    reference_mean = torch.clamp(reference.mean(), source_mean - clump_mean_low, source_mean + clump_mean_high)
    reference_std = torch.clamp(reference.std(), source_std - clump_std_low, source_std + clump_std_high)

    # normalization
    normalized = (source - source_mean) / (source_std + 1e-8)
    normalized = normalized * reference_std + reference_mean

    return normalized


class NormalizeVideoLatentStart(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="NormalizeVideoLatentStart",
            category="model/conditioning",
            description="Normalizes the initial frames of a video latent to match the mean and standard deviation of subsequent reference frames. Helps reduce differences between the starting frames and the rest of the video.",
            inputs=[
                io.Latent.Input("latent"),
                io.Int.Input("start_frame_count", default=4, min=1, max=nodes.MAX_RESOLUTION, step=1, tooltip="Number of latent frames to normalize, counted from the start"),
                io.Int.Input("reference_frame_count", default=5, min=1, max=nodes.MAX_RESOLUTION, step=1, tooltip="Number of latent frames after the start frames to use as reference"),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
            ],
        )

    @classmethod
    def execute(cls, latent, start_frame_count, reference_frame_count) -> io.NodeOutput:
        if latent["samples"].shape[2] <= 1:
            return io.NodeOutput(latent)
        s = latent.copy()
        samples = latent["samples"].clone()

        first_frames = samples[:, :, :start_frame_count]
        reference_frames_data = samples[:, :, start_frame_count:start_frame_count+min(reference_frame_count, samples.shape[2]-1)]
        normalized_first_frames = adaptive_mean_std_normalization(first_frames, reference_frames_data)

        samples[:, :, :start_frame_count] = normalized_first_frames
        s["samples"] = samples
        return io.NodeOutput(s)


class CLIPTextEncodeKandinsky5(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="CLIPTextEncodeKandinsky5",
            display_name="CLIP Text Encode (Kandinsky 5)",
            search_aliases=["kandinsky prompt"],
            category="model/conditioning/kandinsky",
            inputs=[
                io.Clip.Input("clip"),
                io.String.Input("clip_l", multiline=True, dynamic_prompts=True),
                io.String.Input("qwen25_7b", multiline=True, dynamic_prompts=True),
            ],
            outputs=[
                io.Conditioning.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip, clip_l, qwen25_7b) -> io.NodeOutput:
        tokens = clip.tokenize(clip_l)
        tokens["qwen25_7b"] = clip.tokenize(qwen25_7b)["qwen25_7b"]

        return io.NodeOutput(clip.encode_from_tokens_scheduled(tokens))


# one-step timesteps of the reference creativity levels 0-8 at 1x, 2x and 4x
IMAGESR_CREATIVITY = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.1, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.3),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}


class KandinskyImageSRScheduler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="KandinskyImageSRScheduler",
            display_name="Kandinsky ImageSR Scheduler",
            category="model/sampling/schedulers",
            description="Sigmas for Kandinsky ImageSR, which samples in a single euler step. Creativity sets the starting sigma. "
                        "Upscale the image with bicubic by the scale, split it into tiles of 1024x1024 or larger with 25% overlap, encode them with the FLUX.1 VAE, "
                        "and merge the decoded tiles with the same overlap. Larger tiles score slightly higher and use more VRAM.",
            inputs=[
                io.Float.Input("scale", default=2.0, min=1.0, max=4.0, step=0.01, tooltip="The factor the image was upscaled by, 4 for anything larger. Values between 1, 2 and 4 interpolate between the reference levels."),
                io.Float.Input("creativity", default=4.0, min=0.0, max=8.0, step=0.1, tooltip="Higher generates more new detail. Fractional values interpolate between the reference levels."),
            ],
            outputs=[io.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, scale, creativity) -> io.NodeOutput:
        scale = min(max(scale, 1.0), 4.0)
        creativity = min(max(creativity, 0.0), 8.0)
        low = 1 if scale < 2 else 2
        blend = math.log2(scale / low)
        levels = [a + (b - a) * blend for a, b in zip(IMAGESR_CREATIVITY[low], IMAGESR_CREATIVITY[low * 2])]
        i = min(int(creativity), len(levels) - 2)
        t = levels[i] + (levels[i + 1] - levels[i]) * (creativity - i)
        return io.NodeOutput(torch.tensor([t, 0.0]))


class Kandinsky5Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            Kandinsky5ImageToVideo,
            KandinskyS2VImageToVideo,
            NormalizeVideoLatentStart,
            CLIPTextEncodeKandinsky5,
            KandinskyImageSRScheduler,
        ]

async def comfy_entrypoint() -> Kandinsky5Extension:
    return Kandinsky5Extension()
