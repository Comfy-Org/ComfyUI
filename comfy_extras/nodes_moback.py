"""ComfyUI native nodes for MoBack / MoBack-Turbo (arXiv:2612.03507)."""

from __future__ import annotations

from typing_extensions import override

import torch
import torch.nn.functional as F

import comfy.ldm.wan.model_moback as moback_dit
import comfy.model_management
import comfy.text_encoders.qwen_vl
import comfy.utils
import comfy.weight_adapter
import folder_paths
from comfy_api.latest import ComfyExtension, io

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
MULTIMODAL_SYSTEM_PROMPT = (
    "Understand the source video and the editing instruction. Describe the "
    "intended edited video through visual features."
)

TASK_CHOICES = [
    "A: Text-Guided Replacement",
    "B: Background Reference",
    "C: Keyframe Propagation",
]


_QUERY_WEIGHT_CATEGORIES = ("model_patches", "text_encoders", "loras")


def _list_query_weight_files() -> list[str]:
    files = []
    seen = set()
    for category in _QUERY_WEIGHT_CATEGORIES:
        try:
            for name in folder_paths.get_filename_list(category):
                key = f"{category}/{name}"
                if key not in seen:
                    seen.add(key)
                    files.append(key)
        except KeyError:
            continue
    return files or ["<Put query_ema.safetensors in ComfyUI/models/model_patches/>"]


def _resolve_query_weight_path(selection: str) -> str:
    if "/" in selection:
        category, rel = selection.split("/", 1)
        if category in _QUERY_WEIGHT_CATEGORIES:
            path = folder_paths.get_full_path(category, rel)
            if path is not None:
                return path
    for category in _QUERY_WEIGHT_CATEGORIES:
        path = folder_paths.get_full_path(category, selection)
        if path is not None:
            return path
    raise FileNotFoundError(
        f"MoBack query weights '{selection}' not found. Place query_ema.safetensors in ComfyUI/models/model_patches/."
    )


def _parse_anchors(anchor_text: str) -> list[int]:
    if not anchor_text or not anchor_text.strip():
        return []
    try:
        return [int(x.strip()) for x in anchor_text.split(",") if x.strip()]
    except ValueError as exc:
        raise ValueError("anchor_frames must be comma-separated integers, e.g. '0' or '0,24,48'.") from exc


def _query_connector_forward(hidden: torch.Tensor, sd: dict[str, torch.Tensor]) -> torch.Tensor:
    """Apply MoBack's zero-centered RMSNorm (1 + w) and 2-layer GELU MLP connector in FP32."""
    device = hidden.device
    x = hidden.float()
    norm_w = sd["connector_norm.weight"].to(device=device, dtype=torch.float32)
    x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
    x = x * (1.0 + norm_w)

    w0 = sd["connector_mlp.0.weight"].to(device=device, dtype=torch.float32)
    b0 = sd["connector_mlp.0.bias"].to(device=device, dtype=torch.float32)
    w2 = sd["connector_mlp.2.weight"].to(device=device, dtype=torch.float32)
    b2 = sd["connector_mlp.2.bias"].to(device=device, dtype=torch.float32)
    x = F.gelu(F.linear(x, w0, b0))
    return F.linear(x, w2, b2).to(dtype=hidden.dtype)


def _apply_query_lora_to_clip(clip, sd: dict[str, torch.Tensor], lora_alpha: float = 128.0):
    """Clone CLIP and patch Qwen3-VL LM LoRA adapters from query_ema.safetensors via ModelPatcher."""
    clip_patched = clip.clone()
    cond_model = clip_patched.cond_stage_model
    clip_attr = getattr(cond_model, "clip", None)
    if clip_attr is None:
        raise ValueError(
            "Expected a Qwen3-VL-8B CLIP model loaded via Load CLIP "
            "(leave type at 'stable_diffusion' for auto-detection)."
        )

    prefix_src = "backbone.language_model.base_model.model."
    patches = {}
    for key, down in sd.items():
        if not key.startswith(prefix_src) or not key.endswith(".lora_A.default.weight"):
            continue
        base = key[len(prefix_src) : -len(".lora_A.default.weight")]
        up_key = f"{prefix_src}{base}.lora_B.default.weight"
        if up_key not in sd:
            raise ValueError(f"MoBack query checkpoint is missing matching LoRA up weight '{up_key}'.")
        up = sd[up_key]
        target_key = f"{clip_attr}.transformer.model.{base}.weight"
        try:
            target_weight = comfy.utils.get_attr(cond_model, target_key)
        except (AttributeError, IndexError):
            target_weight = None
        if target_weight is None:
            raise ValueError(
                f"MoBack query LoRA target '{target_key}' not found on CLIP '{clip_attr}'. "
                "Ensure Qwen3-VL-8B-Instruct is loaded via Load CLIP (type 'stable_diffusion')."
            )
        target_shape = tuple(target_weight.shape)
        if (
            down.ndim != 2
            or up.ndim != 2
            or up.shape[1] != down.shape[0]
            or (up.shape[0], down.shape[1]) != target_shape
        ):
            raise ValueError(
                f"MoBack query LoRA shape mismatch for '{target_key}': "
                f"up={tuple(up.shape)}, down={tuple(down.shape)}, target={target_shape}."
            )
        adapter = comfy.weight_adapter.LoRAAdapter(
            {key, up_key}, (up, down, float(lora_alpha), None, None, None)
        )
        patches[target_key] = adapter

    if not patches:
        raise ValueError("No Qwen3-VL language-model LoRA weights found in query checkpoint.")

    loaded = clip_patched.patcher.add_patches(patches, strength_patch=1.0)
    if len(loaded) != len(patches):
        raise ValueError(
            f"MoBack query LoRA mismatch: attached {len(loaded)}/{len(patches)} target layers on CLIP '{clip_attr}'. "
            "Ensure Qwen3-VL-8B-Instruct is loaded via Load CLIP (type 'stable_diffusion') and a valid MoBack "
            "query_ema.safetensors checkpoint is selected."
        )
    return clip_patched, clip_attr


def _encode_moback_queries(
    clip,
    query_sd: dict[str, torch.Tensor],
    prompt: str,
    *,
    source_video: torch.Tensor | None,
    fps: float,
    reference_images: torch.Tensor | None,
    anchors: list[int],
    task_code: str,
    video_frame_count: int = 13,
) -> torch.Tensor:
    """Run native ComfyUI Qwen3-VL with MoBack LoRA + 512 learned video queries -> [1, 512, 4096]."""
    clip_patched, clip_attr = _apply_query_lora_to_clip(clip, query_sd, lora_alpha=128.0)
    clip_patched.cond_stage_model.reset_clip_options()
    clip_patched.load_model()
    device = clip_patched.patcher.load_device
    clip_patched.cond_stage_model.set_clip_options({"execution_device": device})

    clip_model = getattr(clip_patched.cond_stage_model, clip_attr)
    transformer = clip_model.transformer
    tokenizer = getattr(clip_patched.tokenizer, clip_attr, clip_patched.tokenizer)

    video_embeds = []
    ref_image_embeds = []

    if source_video is None:
        chat_text = (
            f"<|im_start|>system\n{DEFAULT_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    else:
        total_frames = int(source_video.shape[0])
        selected = min(total_frames, video_frame_count)
        if selected == 1:
            indices = [0]
        else:
            indices = (
                torch.linspace(0, total_frames - 1, selected, dtype=torch.float64)
                .round()
                .to(torch.long)
                .tolist()
            )
        if len(indices) % 2 == 1:
            indices.append(indices[-1])

        h_bar, w_bar = comfy.text_encoders.qwen_vl.qwen2vl_video_smart_resize(
            len(indices), int(source_video.shape[1]), int(source_video.shape[2])
        )
        video_blocks = []
        for i in range(0, len(indices), 2):
            sec = (indices[i] + indices[i + 1]) / (2.0 * max(float(fps), 1e-3))
            video_blocks.append(f"<{sec:.1f} seconds><|vision_start|><|video_pad|><|vision_end|>")
            pair = source_video[indices[i : i + 2], ..., :3]
            video_embeds.append({"type": "video", "data": pair, "size": (h_bar, w_bar), "original_type": "video"})

        user_parts = ["<Video 1>: source video.\n" + "".join(video_blocks)]
        if reference_images is not None and reference_images.shape[0] > 0:
            role_desc = "background appearance reference" if task_code == "B" else "full edited frame"
            for idx, anchor in enumerate(anchors, 1):
                sec = float(anchor) / max(float(fps), 1e-3)
                user_parts.append(
                    f"\n<Picture {idx}>: {role_desc}; target clip frame {anchor} ({sec:.3f}s).\n"
                    "<|vision_start|><|image_pad|><|vision_end|>"
                )
                ref_image_embeds.append(
                    {"type": "image", "data": reference_images[idx - 1 : idx, ..., :3], "original_type": "image"}
                )
        user_parts.append(f"\nEditing instruction:\n{prompt}")
        chat_text = (
            f"<|im_start|>system\n{MULTIMODAL_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{''.join(user_parts)}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )

    raw_tokens = tokenizer.tokenize_with_weights(chat_text, return_word_ids=False, disable_weights=True)
    if isinstance(raw_tokens, dict):
        raw_tokens = next(iter(raw_tokens.values()))

    v_idx, im_idx = 0, 0
    tokens_only = []
    for row in raw_tokens:
        seq = []
        for item in row:
            tok = item[0]
            if isinstance(tok, (int, float)) and int(tok) == 151656 and v_idx < len(video_embeds):
                seq.append(video_embeds[v_idx])
                v_idx += 1
            elif isinstance(tok, (int, float)) and int(tok) == 151655 and im_idx < len(ref_image_embeds):
                seq.append(ref_image_embeds[im_idx])
                im_idx += 1
            else:
                seq.append(tok)
        tokens_only.append(seq)

    with comfy.model_management.cuda_device_context(device):
        prefix_embeds, attn_mask, _, embeds_info = clip_model.process_tokens(tokens_only, device)
        prefix_pos, visual_pos_masks, deepstack = transformer.build_image_inputs(prefix_embeds, embeds_info)
        seq_len = prefix_embeds.shape[1]
        if prefix_pos is None:
            prefix_pos = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(3, -1)

        learned_queries = query_sd["video_queries"].to(device=device, dtype=prefix_embeds.dtype)
        query_count = learned_queries.shape[0]
        queries = learned_queries.unsqueeze(0).expand(prefix_embeds.shape[0], -1, -1)
        full_embeds = torch.cat([prefix_embeds, queries], dim=1)

        if attn_mask is not None:
            full_mask = torch.cat([attn_mask, attn_mask.new_ones(attn_mask.shape[0], query_count)], dim=1)
        else:
            full_mask = None

        next_pos = int(prefix_pos.max().item()) + 1
        query_pos = (next_pos + torch.arange(query_count, device=device, dtype=prefix_pos.dtype)).unsqueeze(0).expand(3, -1)
        full_pos = torch.cat([prefix_pos, query_pos], dim=-1)

        if visual_pos_masks is not None:
            full_vis_mask = torch.cat(
                [visual_pos_masks, torch.zeros((visual_pos_masks.shape[0], query_count), dtype=torch.bool, device=device)],
                dim=1,
            )
        else:
            full_vis_mask = None

        _, intermediate = transformer(
            None,
            attention_mask=full_mask,
            embeds=full_embeds,
            intermediate_output=-1,
            final_layer_norm_intermediate=False,
            position_ids=full_pos,
            visual_pos_masks=full_vis_mask,
            deepstack_embeds=deepstack,
        )
        query_hidden = intermediate[:, -query_count:]
        return _query_connector_forward(query_hidden, query_sd).to(device="cpu")


class MoBackConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MoBackConditioning",
            display_name="MoBack Conditioning",
            category="conditioning/video_models",
            description=(
                "Encode MoBack-Turbo multimodal query conditioning (Qwen3-VL + query_ema.safetensors) "
                "and source/reference Wan 2.1 VAE latents for mask-free video background replacement "
                "(Tasks A / B / C) or Stage-1 T2V when source_video is omitted."
            ),
            inputs=[
                io.Clip.Input("clip"),
                io.Combo.Input("query_weights", options=_list_query_weight_files()),
                io.Vae.Input("vae"),
                io.String.Input("prompt", multiline=True, default="Replace the background with a sunlit garden."),
                io.Combo.Input("task", options=TASK_CHOICES),
                io.Float.Input("fps", default=24.0, min=1.0, max=120.0, step=0.5),
                io.Int.Input("width", default=832, min=16, max=4096, step=16),
                io.Int.Input("height", default=480, min=16, max=4096, step=16),
                io.Int.Input("length", default=49, min=1, max=4096, step=4),
                io.String.Input("anchor_frames", default="", tooltip="Tasks B/C: 0-based frame indices, e.g. '0' or '0,24,48'."),
                io.Image.Input("source_video", optional=True),
                io.Image.Input("reference_images", optional=True),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Conditioning.Output(display_name="negative"),
                io.Latent.Output(display_name="latent"),
            ],
        )

    @classmethod
    def execute(
        cls,
        clip,
        query_weights,
        vae,
        prompt,
        task,
        fps,
        width,
        height,
        length,
        anchor_frames,
        source_video=None,
        reference_images=None,
    ) -> io.NodeOutput:
        task_code = task.strip()[:1].upper()
        anchors = _parse_anchors(anchor_frames)
        ref_count = 0 if reference_images is None else int(reference_images.shape[0])

        if source_video is not None:
            vae_dim = getattr(vae, "latent_dim", None)
            vae_channels = getattr(vae, "latent_channels", None)
            vae_downscale = getattr(vae, "downscale_index_formula", None)
            if vae_dim != 3 or vae_channels != 16 or (vae_downscale is not None and tuple(vae_downscale) != (4, 8, 8)):
                raise ValueError(
                    f"MoBack requires a 16-channel Wan 2.1 video VAE (4x8x8 downscale), "
                    f"got latent_dim={vae_dim}, latent_channels={vae_channels}, downscale={vae_downscale}. "
                    "Load wan_2.1_vae.safetensors (not the 48-channel Wan 2.2 VAE)."
                )
            expected_counts = (0,) if task_code == "A" else (1, 2, 3)
            if ref_count != len(anchors) or ref_count not in expected_counts:
                raise ValueError(
                    "Task A takes no reference_images/anchor_frames. Tasks B and C require 1-3 images and one anchor per image."
                )
            src = source_video[:length, ..., :3]
            out_frames = int(src.shape[0])
            # Wan 2.1 VAE encodes 4N+1 pixel frames (truncating incomplete trailing frames).
            effective_frames = 1 + ((out_frames - 1) // 4) * 4
            if anchors and (min(anchors) < 0 or max(anchors) >= effective_frames):
                raise ValueError(
                    f"anchor_frames {anchors} out of range for effective encoded clip length {effective_frames} "
                    f"(from {out_frames} frames capped by length={length})."
                )
            src = src[:effective_frames]
            if src.shape[1] != height or src.shape[2] != width:
                src = comfy.utils.common_upscale(src.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
            refs = None
            if ref_count > 0:
                refs = reference_images[:ref_count, ..., :3]
                if refs.shape[1] != height or refs.shape[2] != width:
                    refs = comfy.utils.common_upscale(refs.movedim(-1, 1), width, height, "bilinear", "center").movedim(1, -1)
        else:
            if ref_count > 0 or len(anchors) > 0:
                raise ValueError(
                    "reference_images and anchor_frames require source_video to be connected "
                    "(or remove them for text-to-video generation)."
                )
            src, refs = None, None
            out_frames = int(length)

        query_path = _resolve_query_weight_path(query_weights)
        query_sd = comfy.utils.load_torch_file(query_path)

        context = _encode_moback_queries(
            clip,
            query_sd,
            prompt,
            source_video=src,
            fps=fps,
            reference_images=refs,
            anchors=anchors,
            task_code=task_code,
        )

        extra_cond = {}
        if src is not None:
            source_latents = vae.encode(src)
            extra_cond["source_latents"] = source_latents
            latent_shape = list(source_latents.shape)
            if refs is not None and ref_count > 0:
                ref_lat_list = [vae.encode(refs[i : i + 1]) for i in range(ref_count)]
                extra_cond["moback_reference_latents"] = torch.cat(ref_lat_list, dim=2)
                mapped = [moback_dit.pixel_frame_to_vae_anchor(a) for a in anchors]
                if any(m[0] >= source_latents.shape[2] for m in mapped):
                    raise ValueError(
                        f"Mapped anchor latent indices {[m[0] for m in mapped]} exceed encoded source latent length "
                        f"{source_latents.shape[2]}."
                    )
                extra_cond["reference_kind_ids"] = torch.full((1, ref_count), 0 if task_code == "B" else 1, dtype=torch.long)
                extra_cond["anchor_latent_indices"] = torch.tensor([[m[0] for m in mapped]], dtype=torch.long)
                extra_cond["anchor_subframe_ids"] = torch.tensor([[m[1] for m in mapped]], dtype=torch.long)
        else:
            latent_shape = [1, 16, ((out_frames - 1) // 4) + 1, height // 8, width // 8]

        positive = [[context, extra_cond]]
        negative = [[torch.zeros_like(context), extra_cond]]
        latent = {"samples": torch.zeros(latent_shape, device=comfy.model_management.intermediate_device())}
        return io.NodeOutput(positive, negative, latent)


class MoBackExtractKeyframes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MoBackExtractKeyframes",
            display_name="MoBack Extract Keyframes",
            category="conditioning/video_models",
            description="Extract 1-3 anchor frames from a video IMAGE batch for in-graph Task C keyframe editing.",
            inputs=[
                io.Image.Input("images"),
                io.String.Input("anchor_frames", default="0", tooltip="Comma-separated 0-based frame indices, e.g. '0' or '0,24,48'."),
            ],
            outputs=[
                io.Image.Output(display_name="keyframes"),
                io.String.Output(display_name="anchor_frames"),
            ],
        )

    @classmethod
    def execute(cls, images, anchor_frames) -> io.NodeOutput:
        anchors = _parse_anchors(anchor_frames)
        if not anchors or len(anchors) > 3:
            raise ValueError("Provide 1 to 3 anchor frame indices.")
        total = int(images.shape[0])
        if min(anchors) < 0 or max(anchors) >= total:
            raise ValueError(f"Anchor indices {anchors} are out of range for batch of {total} frames.")
        idx = torch.tensor(anchors, dtype=torch.long, device=images.device)
        return io.NodeOutput(images.index_select(0, idx), anchor_frames)


class MoBackExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MoBackConditioning, MoBackExtractKeyframes]


async def comfy_entrypoint() -> MoBackExtension:
    return MoBackExtension()
