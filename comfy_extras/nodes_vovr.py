from typing_extensions import override
import torch
import torch.nn.functional as F

from comfy_api.latest import ComfyExtension, io
import comfy.model_management
import comfy.utils
from comfy.ldm.wan.model_vovr import VOVRGrid, vovr_nlatent

_VOVR_DINO_LAYER = 8
_VOVR_DINO_RES = 448


def _resize_frames(images: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return images[..., :3]
    t, h, w = images.shape[:3]
    out = torch.empty((t, h * scale, w * scale, 3), device=comfy.model_management.intermediate_device(), dtype=torch.float32)
    pbar = comfy.utils.ProgressBar(t) if t > 1 else None
    for i in range(t):
        comfy.model_management.throw_exception_if_processing_interrupted()
        x = images[i, ..., :3].movedim(-1, 0).unsqueeze(0).float()
        out[i] = F.interpolate(x, scale_factor=scale, mode="bilinear", align_corners=False)[0].movedim(0, -1)
        if pbar is not None:
            pbar.update(1)
    return out


def _padded_frame(images: torch.Tensor, index: int, device) -> torch.Tensor:
    idx = min(index, len(images) - 1)
    x = images[idx, :, :, :3].movedim(-1, 0).unsqueeze(0).to(device=device, dtype=torch.float32)
    pad_h = (-x.shape[2]) % 16
    pad_w = (-x.shape[3]) % 16
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x


def _extract_vovr_dino(clip_vision, images: torch.Tensor, grid: VOVRGrid, batch_size: int) -> torch.Tensor:
    if getattr(clip_vision, "model_type", None) != "dinov2":
        raise ValueError("VOVR Conditioning requires a DINOv2 ViT-B/14 CLIP Vision model (dinov2-base / dinov2_vitb14).")
    comfy.model_management.load_model_gpu(clip_vision.patcher)
    device = clip_vision.load_device
    dtype = clip_vision.dtype
    mean = torch.tensor(clip_vision.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(clip_vision.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

    num_tiles = len(grid.coords)
    num_chunks = len(grid.chunks)
    count = vovr_nlatent(grid.shape[0])
    embed_dim = clip_vision.model.embed_dim
    tokens = torch.empty(
        (num_tiles, num_chunks, (_VOVR_DINO_RES // 14) ** 2, embed_dim),
        device=comfy.model_management.intermediate_device(),
        dtype=torch.float32,
    )
    pbar = comfy.utils.ProgressBar(num_tiles * count)

    for b in range(0, num_tiles, batch_size):
        batch_coords = grid.coords[b:b + batch_size]
        history: dict[int, torch.Tensor] = {}
        for k, (start, end, lo) in enumerate(grid.chunks):
            history = {i: v for i, v in history.items() if i >= lo}
            for i in range(start, end):
                comfy.model_management.throw_exception_if_processing_interrupted()
                canvas = _padded_frame(images, max(0, 4 * i - 3), device)
                crops = torch.cat([canvas[:, :, ys, xs] for ys, xs in (grid.region(ij) for ij in batch_coords)], dim=0)
                crops = (crops - mean) / std
                crops = F.interpolate(crops, (_VOVR_DINO_RES, _VOVR_DINO_RES), mode="bicubic", align_corners=False)
                feats = clip_vision.model.get_intermediate_layers(
                    crops.to(dtype=dtype), [_VOVR_DINO_LAYER], apply_norm=False
                )[0][0]
                history[i] = feats.float()
                pbar.update(len(batch_coords))
            tokens[b:b + len(batch_coords), k] = torch.stack(list(history.values()), dim=1).mean(dim=1).to(tokens.device)
    return tokens


class VOVRConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VOVRConditioning",
            display_name="VOVR Conditioning",
            category="conditioning/video_models",
            description="Prepare vision-only conditioning, empty target latent, and resized reference frames for VOVR-Fast. Sample with 1 step at cfg 1 using Euler.",
            inputs=[
                io.ClipVision.Input("clip_vision", tooltip="DINOv2 ViT-B/14 vision encoder."),
                io.Vae.Input("vae", tooltip="VOVR encoder (tae_bi_ema or fcvae_ema)."),
                io.Image.Input("images", tooltip="Input low-quality image or video frames."),
                io.Int.Input("scale", default=2, min=1, max=4, tooltip="Upscale factor. Use 1 to restore at original resolution."),
                io.Int.Input("tile_size", default=512, min=128, max=1024, step=16, tooltip="Spatial tile size in output pixels."),
                io.Int.Input("tile_overlap", default=128, min=0, max=1008, step=16, tooltip="Spatial overlap between adjacent tiles in output pixels."),
                io.Int.Input("dino_batch_size", default=4, min=1, max=16, tooltip="Number of tiles encoded per DINOv2 batch. Lower this if short on VRAM."),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive"),
                io.Latent.Output(display_name="latent"),
                io.Image.Output(display_name="resized_images"),
            ],
        )

    @classmethod
    def execute(cls, clip_vision, vae, images, scale=2, tile_size=512, tile_overlap=128, dino_batch_size=4) -> io.NodeOutput:
        if images.ndim != 4 or images.shape[0] < 1 or min(images.shape[1], images.shape[2]) < 16:
            raise ValueError("VOVR requires RGB frames at least 16x16.")
        resized = _resize_frames(images, scale)
        shape_thw = (resized.shape[0], resized.shape[1], resized.shape[2])
        grid = VOVRGrid(shape_thw, tile_size, tile_overlap)

        lq_latent = vae.encode(resized)
        dino_tokens = _extract_vovr_dino(clip_vision, resized, grid, dino_batch_size)

        empty_cond = torch.zeros((1, 1, 1), device=comfy.model_management.intermediate_device())
        positive = [[
            empty_cond,
            {
                "vovr_lq_latent": lq_latent,
                "vovr_dino": dino_tokens.unsqueeze(0),
                "vovr_grid": (shape_thw, tile_size, tile_overlap),
            },
        ]]
        empty_latent = torch.zeros_like(lq_latent, device=comfy.model_management.intermediate_device())
        return io.NodeOutput(positive, {"samples": empty_latent}, resized)


class VOVRDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VOVRDecode",
            display_name="VOVR Decode",
            category="latent",
            description="Decode VOVR-Fast latents with LRDec (fast, requires resized_images as reference) or FC-VAE (full detail, reference optional).",
            inputs=[
                io.Vae.Input("vae", tooltip="VOVR decoder (lrdec_4k_ema or fcvae_ema)."),
                io.Latent.Input("samples"),
                io.Image.Input("reference", optional=True, tooltip="Connect resized_images from VOVR Conditioning. Required for LRDec; optional for FC-VAE."),
                io.Int.Input("tile_size", default=512, min=128, max=1024, step=16, tooltip="Spatial tile size in output pixels."),
                io.Int.Input("tile_overlap", default=128, min=0, max=1008, step=16, tooltip="Spatial overlap between adjacent tiles in output pixels."),
            ],
            outputs=[
                io.Image.Output(),
            ],
        )

    @classmethod
    def execute(cls, vae, samples, reference=None, tile_size=512, tile_overlap=128) -> io.NodeOutput:
        decoded = vae.decode(
            samples["samples"],
            vae_options={
                "reference": reference,
                "tile_size": tile_size,
                "tile_overlap": tile_overlap,
            },
        )
        out = decoded.reshape(-1, *decoded.shape[-3:])
        if reference is not None and tuple(out.shape[:3]) != tuple(reference.shape[:3]):
            raise ValueError(f"VOVR Decode produced shape {tuple(out.shape[:3])}, expected {tuple(reference.shape[:3])} matching reference.")
        return io.NodeOutput(out)


class VOVRExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            VOVRConditioning,
            VOVRDecode,
        ]


async def comfy_entrypoint() -> VOVRExtension:
    return VOVRExtension()
