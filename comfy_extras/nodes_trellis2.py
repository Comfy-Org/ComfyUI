from typing_extensions import override
from comfy_api.latest import ComfyExtension, IO, Types, io
from comfy.ldm.trellis2.vae import SparseTensor
from comfy.ldm.trellis2.model import build_proj_transform_matrix, compute_stage_proj_feats
from comfy.ldm.trellis2 import texture_guide

from comfy_extras.nodes_mesh_postprocess import pack_variable_mesh_batch, get_mesh_batch_item, _prepare_gpu_mesh_processing
import comfy.latent_formats
import comfy.model_management
import comfy.utils
import logging
import math
import torch
import torch.nn.functional as F

ShapeSubdivides = io.Custom("SHAPE_SUBDIVIDES")

tex_slat_format = comfy.latent_formats.Trellis2TexSLAT()

def shape_norm(vae, shape_latent, coords):
    feats = vae.first_stage_model.latent_format.process_out(shape_latent)
    return SparseTensor(feats=feats, coords=coords)


def _move_sparse_tensor_uncached(tensor, device):
    return SparseTensor(
        feats=tensor.feats.to(device),
        coords=tensor.coords.to(device),
        shape=tensor.shape,
        scale=tensor._scale,
    )


def _sparse_vae_decode_memory(point_count, dtype):
    # Last 128-channel stage: feature intermediates plus 27 int32 neighbor indices,
    # plus sparse-convolution workspace.
    bytes_per_point = 896 * comfy.model_management.dtype_size(dtype) + 27 * 4
    return 2 * 1024 ** 3 + int(point_count) * bytes_per_point


def infer_batched_coord_layout(coords):
    if coords.ndim != 2 or coords.shape[1] != 4:
        raise ValueError(f"Expected Trellis2 coords with shape [N, 4], got {tuple(coords.shape)}")

    if coords.shape[0] == 0:
        raise ValueError("Trellis2 coords can't be empty")

    batch_ids = coords[:, 0].to(torch.int64)
    if (batch_ids < 0).any():
        raise ValueError(f"Trellis2 batch ids must be non-negative, got {batch_ids.unique(sorted=True).tolist()}")
    batch_size = int(batch_ids.max().item()) + 1
    counts = torch.bincount(batch_ids, minlength=batch_size)

    if (counts == 0).any():
        raise ValueError(f"Non-contiguous Trellis2 batch ids in coords: {batch_ids.unique(sorted=True).tolist()}")

    max_tokens = int(counts.max().item())
    return batch_size, counts, max_tokens


def split_batched_coords(coords, coord_counts):
    if coord_counts.ndim != 1:
        raise ValueError(f"Trellis2 coord_counts must be 1D, got shape {tuple(coord_counts.shape)}")
    counts = [int(count) for count in coord_counts.tolist()]
    if any(count < 0 for count in counts):
        raise ValueError(f"Trellis2 coord_counts must be non-negative, got {counts}")
    if sum(counts) != coords.shape[0]:
        raise ValueError(
            f"Trellis2 coord_counts total {sum(counts)} does not match coords rows {coords.shape[0]}"
        )

    batch_ids = coords[:, 0].to(torch.int64)
    order = torch.argsort(batch_ids, stable=True)
    sorted_coords = coords.index_select(0, order)
    sorted_batch_ids = batch_ids.index_select(0, order)

    items = []
    start = 0
    for i, count in enumerate(counts):
        coords_i = sorted_coords[start:start + count]
        ids_i = sorted_batch_ids[start:start + count]
        if coords_i.shape[0] != count or not torch.all(ids_i == i):
            raise ValueError(f"Trellis2 coords rows for batch {i} expected {count}, got {coords_i.shape[0]}")
        items.append(coords_i)
        start += count
    return items

def flatten_batched_sparse_latent(samples, coords, coord_counts):
    samples = samples.squeeze(-1).transpose(1, 2)
    if coord_counts is None:
        return samples.reshape(-1, samples.shape[-1]), coords

    coords_items = split_batched_coords(coords, coord_counts)
    feat_list = []
    coord_list = []
    for i, coords_i in enumerate(coords_items):
        count = coords_i.shape[0]
        feat_list.append(samples[i, :count])
        coord_list.append(coords_i)

    return torch.cat(feat_list, dim=0), torch.cat(coord_list, dim=0)


def split_batched_sparse_latent(samples, coords, coord_counts):
    samples = samples.squeeze(-1).transpose(1, 2)
    if coord_counts is None:
        return [(samples.reshape(-1, samples.shape[-1]), coords)]

    coords_items = split_batched_coords(coords, coord_counts)
    items = []
    for i, coords_i in enumerate(coords_items):
        count = coords_i.shape[0]
        items.append((samples[i, :count], coords_i))
    return items

class VaeDecodeShapeTrellis(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="VaeDecodeShapeTrellis",
            display_name="Trellis2 VAE Decode Shape",
            category="model/latent/trellis",
            inputs=[
                IO.Latent.Input("samples"),
                IO.Vae.Input("vae"),
            ],
            outputs=[
                IO.Mesh.Output("mesh"),
                ShapeSubdivides.Output(display_name = "shape_subdivides"),
            ]
        )

    @classmethod
    def execute(cls, samples, vae):
        # Mesh grid_size must match the actual coord resolution the upstream
        # stage was run at (1024 cascade -> 64, 1536 cascade -> 96). The VAE's
        # built-in `.resolution` buffer defaults to 1024 and is otherwise stale;
        # take coord_resolution from the latent dict if the stage node set it.
        coord_resolution = samples.get("coord_resolution")
        if coord_resolution is not None:
            resolution = int(coord_resolution) * 16
        else:
            resolution = int(vae.first_stage_model.resolution.item())
        model_frame = samples.get("model_frame", "y_up")
        sample_tensor = samples["samples"]
        device = comfy.model_management.get_torch_device()
        coords = samples["coords"]
        surface_point_estimate = resolution * resolution * 5 // 4
        vae.prepare_decode(
            sample_tensor.shape,
            memory_required=_sparse_vae_decode_memory(surface_point_estimate, vae.vae_dtype),
        )
        trellis_vae = vae.first_stage_model
        coord_counts = samples.get("coord_counts")

        samples = samples["samples"]
        if coord_counts is None:
            samples, coords = flatten_batched_sparse_latent(samples, coords, coord_counts)
            samples = shape_norm(vae, samples.to(device), coords.to(device))
            mesh, subs = trellis_vae.decode_shape_slat(samples.to(vae.vae_dtype), resolution)
        else:
            split_items = split_batched_sparse_latent(samples, coords, coord_counts)
            mesh = []
            subs_per_sample = []
            for feats_i, coords_i in split_items:
                coords_i = coords_i.to(device).clone()
                coords_i[:, 0] = 0
                sample_i = shape_norm(vae, feats_i.to(device), coords_i)
                mesh_i, subs_i = trellis_vae.decode_shape_slat(sample_i.to(vae.vae_dtype), resolution)
                mesh.append(mesh_i[0])
                subs_per_sample.append(subs_i)

            subs = []
            for stage_index in range(len(subs_per_sample[0])):
                stage_tensors = [sample_subs[stage_index] for sample_subs in subs_per_sample]
                feats_list = [stage_tensor.feats for stage_tensor in stage_tensors]
                coords_list = [stage_tensor.coords for stage_tensor in stage_tensors]
                subs.append(SparseTensor.from_tensor_list(feats_list, coords_list))

        # Rotate Z-up (Trellis2 training frame) vertices to glTF Y-up. Pixal3D outputs are already Y-up.
        if model_frame == "z_up":
            vert_list = [torch.stack([v[..., 0], v[..., 2], -v[..., 1]], dim=-1).float().cpu()
                         for v, _ in mesh]
        else:
            vert_list = [v.float().cpu() for v, _ in mesh]
        face_list = [f.int().cpu() for _, f in mesh]
        if all(v.shape == vert_list[0].shape for v in vert_list) and all(f.shape == face_list[0].shape for f in face_list):
            mesh = Types.MESH(vertices=torch.stack(vert_list), faces=torch.stack(face_list))
        else:
            mesh = pack_variable_mesh_batch(vert_list, face_list)
        output_device = comfy.model_management.intermediate_device()
        subs = [_move_sparse_tensor_uncached(sub, output_device) for sub in subs]
        return IO.NodeOutput(mesh, subs)

class VaeDecodeTextureTrellis(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="VaeDecodeTextureTrellis",
            display_name="Trellis2 VAE Decode Texture",
            category="model/latent/trellis",
            inputs=[
                IO.Latent.Input("samples"),
                IO.Vae.Input("vae"),
                ShapeSubdivides.Input("shape_subdivides",
                                 tooltip=(
                                    "Shape information used to guide higher-detail reconstruction during decoding. "
                                    "Helps preserve structure consistency at higher resolutions."
                                 )),
            ],
            outputs=[
                IO.Voxel.Output("voxel_colors"),
            ]
        )

    @classmethod
    def execute(cls, samples, vae, shape_subdivides):
        sample_tensor = samples["samples"]
        device = comfy.model_management.get_torch_device()
        coords = samples["coords"]
        vae.prepare_decode(
            sample_tensor.shape,
            memory_required=_sparse_vae_decode_memory(shape_subdivides[-1].feats.shape[0], vae.vae_dtype),
        )
        trellis_vae = vae.first_stage_model
        coord_counts = samples.get("coord_counts")
        model_frame = samples.get("model_frame", "y_up")
        coord_resolution = samples.get("coord_resolution")

        samples = samples["samples"]
        samples, coords = flatten_batched_sparse_latent(samples, coords, coord_counts)
        samples = samples.to(device)
        feats = tex_slat_format.process_out(samples)
        samples = SparseTensor(feats=feats, coords=coords.to(device))
        shape_subdivides = [_move_sparse_tensor_uncached(sub, device) for sub in shape_subdivides]

        voxel = trellis_vae.decode_tex_slat(samples.to(vae.vae_dtype), shape_subdivides)
        # Keep all decoded channels. The texture VAE emits 6: base_color (0:3),
        # metallic (3), roughness (4), alpha (5) — all in [0, 1]. Vertex-color
        # consumers (PaintMesh) slice [:3]
        color_feats = voxel.feats
        voxel_coords = voxel.coords

        if coord_resolution is not None:
            tex_resolution = int(coord_resolution) * 16
        elif voxel_coords.numel() > 0 and voxel_coords.shape[-1] >= 3:
            spatial = voxel_coords[:, -3:] if voxel_coords.shape[-1] == 4 else voxel_coords
            max_idx = int(spatial.max().item()) + 1
            tex_resolution = next((r for r in (256, 512, 1024, 1536, 2048) if r >= max_idx), max_idx)
        else:
            tex_resolution = 1024

        # Remap Z-up voxel coords to Y-up: (x, y, z) -> (x, z, R-1-y), matching the
        # R_x(-90°) applied to mesh vertices in VaeDecodeShapeTrellis. Keeps PaintMesh's
        # NN lookup correctly aligned without it needing to know the source frame.
        if model_frame == "z_up" and voxel_coords.numel() > 0 and voxel_coords.shape[-1] >= 3:
            R = tex_resolution
            if voxel_coords.shape[-1] == 4:
                batch_col = voxel_coords[:, :1]
                spatial = voxel_coords[:, 1:]
                spatial_yup = torch.stack(
                    [spatial[:, 0], spatial[:, 2], (R - 1) - spatial[:, 1]], dim=-1
                )
                voxel_coords = torch.cat([batch_col, spatial_yup], dim=-1)
            else:
                voxel_coords = torch.stack(
                    [voxel_coords[:, 0], voxel_coords[:, 2], (R - 1) - voxel_coords[:, 1]],
                    dim=-1,
                )

        output_device = comfy.model_management.intermediate_device()
        voxel_coords = voxel_coords.to(output_device)
        color_feats = color_feats.to(output_device)
        voxel = Types.VOXEL(voxel_coords, color_feats, tex_resolution)
        return IO.NodeOutput(voxel)

class VaeDecodeStructureTrellis2(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="VaeDecodeStructureTrellis2",
            display_name="Trellis2 VAE Decode Structure",
            category="model/latent/trellis",
            inputs=[
                IO.Latent.Input("samples"),
                IO.Vae.Input("vae"),
                IO.Combo.Input("resolution", options=["32", "64"], default="32"),
            ],
            outputs=[
                IO.Voxel.Output("voxel"),
            ]
        )

    @classmethod
    def execute(cls, samples, vae, resolution):
        resolution = int(resolution)
        sample_tensor = samples["samples"]
        sample_tensor = sample_tensor[:, :8]
        batch_number = vae.prepare_decode(sample_tensor.shape)
        shape_vae = vae.first_stage_model
        load_device = comfy.model_management.get_torch_device()
        decoded_batches = []
        for start in range(0, sample_tensor.shape[0], batch_number):
            sample_chunk = sample_tensor[start:start + batch_number].to(load_device)
            decoded_batches.append(shape_vae.decode_structure(sample_chunk.to(vae.vae_dtype)) > 0)
        decoded = torch.cat(decoded_batches, dim=0)
        current_res = decoded.shape[2]

        if current_res != resolution:
            ratio = current_res // resolution
            decoded = torch.nn.functional.max_pool3d(decoded.float(), ratio, ratio, 0) > 0.5
        voxel_data = decoded.squeeze(1).float()
        return IO.NodeOutput(Types.VOXEL(voxel_data))

class Trellis2UpsampleStage(IO.ComfyNode):
    """Cascade-upsamples a 512-resolution shape latent into high-resolution
    sparse coords and sets up the second shape-stage sampling pass at the
    target resolution, attaching per-stage metadata to the conditioning for
    the model to consume via extra_conds."""
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2UpsampleStage",
            category="model/conditioning/trellis",
            display_name="Trellis2 Upsample Stage",
            inputs=[
                IO.Conditioning.Input("positive"),
                IO.Conditioning.Input("negative"),
                IO.Latent.Input("shape_latent", tooltip="The 512-resolution shape latent output from the first shape-stage KSampler."),
                IO.Vae.Input("vae"),
                IO.Int.Input("target_resolution", default=1024, min=1024, max=2048, step=128,
                             tooltip="Voxel resolution of the upsampled shape. Higher = more detail, more VRAM."),
                IO.Int.Input("max_tokens", default=49152, min=0, max=1048576, step=4096, optional=True, advanced=True,
                             tooltip="Sparse voxel budget for the second shape pass. The resolution is lowered in "
                                     "steps of 128 (not below 1024) until every sample fits, as in the original "
                                     "pipeline. 0 = always use target_resolution."),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ]
        )

    @staticmethod
    def _quantize_unique(hr_coords: torch.Tensor, lr_resolution: int, hr_resolution: int, pixal3d_mode: bool = False) -> torch.Tensor:
        # Trellis2 uses `floor((c+0.5) * grid_res / lr_res)
        # Pixal3D uses `round((c+0.5) * (grid_res-1) / lr_res)`
        # this is a half-cell spatial shift. Branch so each upstream is matched bit-for-bit.
        grid_res = hr_resolution // 16
        spatial = hr_coords[:, 1:].float()
        if pixal3d_mode:
            spatial.add_(0.5).mul_((grid_res - 1) / lr_resolution).round_()
        else:
            spatial.add_(0.5).mul_(grid_res / lr_resolution)
        quant = torch.cat([hr_coords[:, :1], spatial.int()], dim=1)
        return quant.unique(dim=0)

    @classmethod
    def execute(cls, positive, negative, shape_latent, vae, target_resolution, max_tokens=49152):
        device = comfy.model_management.get_torch_device()
        vae.prepare_decode(shape_latent["samples"].shape)

        coord_counts = shape_latent.get("coord_counts")
        shape_vae = vae.first_stage_model
        lr_resolution = 512
        proj_pack = _proj_pack_from_conditioning(positive)
        pixal3d_mode = proj_pack is not None

        # Decode each sample's HR coords, then search for the largest hr_resolution
        # that fits under max_tokens across all samples.
        if coord_counts is None:
            feats, coords_512 = flatten_batched_sparse_latent(
                shape_latent["samples"], shape_latent["coords"], coord_counts,
            )
            slat = shape_norm(vae, feats.to(device), coords_512.to(device))
            sample_hr_coords = [shape_vae.upsample_shape(slat.to(vae.vae_dtype), upsample_times=4)]
        else:
            items = split_batched_sparse_latent(
                shape_latent["samples"], shape_latent["coords"], coord_counts,
            )
            sample_hr_coords = []
            for feats_i, coords_i in items:
                coords_i = coords_i.to(device).clone()
                coords_i[:, 0] = 0
                slat_i = shape_norm(vae, feats_i.to(device), coords_i)
                sample_hr_coords.append(shape_vae.upsample_shape(slat_i.to(vae.vae_dtype), upsample_times=4))

        hr_resolution = target_resolution
        while True:
            quant_unique_list = [
                cls._quantize_unique(hr_coords_i, lr_resolution, hr_resolution, pixal3d_mode)
                for hr_coords_i in sample_hr_coords
            ]
            num_tokens = max(qu.shape[0] for qu in quant_unique_list)
            if max_tokens <= 0 or num_tokens < max_tokens or hr_resolution <= 1024:
                break
            hr_resolution = max(1024, hr_resolution - 128)  # API prompts can skip the 128 step
        if hr_resolution != target_resolution:
            logging.info(f"Trellis2UpsampleStage: resolution reduced from {target_resolution} to {hr_resolution} "
                         f"for max_tokens={max_tokens} ({num_tokens} tokens).")

        # Rewrite batch column to match per-sample offset and concat.
        per_sample_counts = []
        for sample_offset, qu in enumerate(quant_unique_list):
            qu[:, 0] = sample_offset
            per_sample_counts.append(int(qu.shape[0]))
        coords = torch.cat(quant_unique_list, dim=0)
        counts = torch.tensor(per_sample_counts, dtype=torch.int64)
        coord_resolution = hr_resolution // 16

        batch_size, _, max_tokens_out = infer_batched_coord_layout(coords)
        latent = torch.zeros(batch_size, 32, max_tokens_out, 1)

        extras = {
            "trellis2_generation_mode": "shape_generation",
            "trellis2_coords": coords,
            "trellis2_coord_counts": counts,
            "trellis2_coord_resolution": coord_resolution,
        }
        if proj_pack is not None:
            extras["trellis2_proj_feats"] = compute_stage_proj_feats(
                proj_pack, "shape_1024", coords=coords, coord_resolution=coord_resolution,
            )
        positive_out = _conditioning_set_extras(positive, extras)
        negative_out = _conditioning_set_extras(negative, extras)
        out_latent = {"samples": latent, "coords": coords, "coord_counts": counts,
                      "coord_resolution": coord_resolution, "type": "trellis2",
                      "model_frame": shape_latent.get("model_frame",
                                                       "y_up" if proj_pack is not None else "z_up")}
        return IO.NodeOutput(positive_out, negative_out, out_latent)

def _dinov3_encode(model, image_bchw, image_size, want_patches=False):
    """Run DINOv3 once at the requested resolution.

    image_bchw: [B, 3, H, W] float in [0, 1] (any source resolution; resized here).
    Returns the full sequence tensor (Trellis2 path) or a dict with the global
    tokens split out + a 2D patch grid (Pixal3D path) when `want_patches=True`.
    """
    model_internal = model.model
    device = comfy.model_management.get_torch_device()
    img_t = comfy.utils.common_upscale(image_bchw, image_size, image_size, "lanczos", "disabled").to(device)
    mean = torch.tensor(model.image_mean or [0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor(model.image_std or [0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    img_t = (img_t - mean) / std
    if not want_patches:
        return model_internal(img_t, skip_norm_elementwise=True)[0]
    # SDForcer multi-layer features: layer-normed patch maps after blocks 6, 12 and 18, from the same pass
    tokens, intermediates = model_internal(img_t, skip_norm_elementwise=True, intermediate_layers=(5, 11, 17))[:2]
    h_p = w_p = image_size // 16
    n_reg = tokens.shape[1] - 1 - h_p * w_p
    ml_maps = torch.cat([F.layer_norm(h[:, 1 + n_reg:], h.shape[-1:]) for h in intermediates], dim=-1)
    return {"tokens": tokens[:, :1 + n_reg], "patches_2d": _dinov3_patches_to_2d(tokens, image_size),
            "ml_maps": ml_maps.reshape(-1, h_p, w_p, ml_maps.shape[-1]).movedim(-1, 1).contiguous()}


class Trellis2Conditioning(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2Conditioning",
            display_name="Trellis2 Conditioning",
            category="model/conditioning/trellis",
            inputs=[
                IO.ClipVision.Input("clip_vision_model"),
                IO.Image.Input("image", tooltip="Preprocessed image from ImageCropToMask (pad_factor=1.0 for TRELLIS.2)."),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
            ]
        )

    @classmethod
    def execute(cls, clip_vision_model, image) -> IO.NodeOutput:
        out_device = comfy.model_management.intermediate_device()
        cond = _dino_encode_batch(clip_vision_model, image, out_device)
        cond_512_batched, cond_1024_batched = cond["global_512"], cond["global_1024"]
        neg_cond_batched = torch.zeros_like(cond_512_batched)
        neg_embeds_batched = torch.zeros_like(cond_1024_batched)

        positive = [[cond_512_batched, {"embeds": cond_1024_batched}]]
        negative = [[neg_cond_batched, {"embeds": neg_embeds_batched}]]
        return IO.NodeOutput(positive, negative)

def _proj_pack_from_conditioning(conditioning):
    """Return the proj_feat_pack dict embedded in a Pixal3D conditioning (or None
    for vanilla Trellis2 / no conditioning connected). Pixal3DConditioning ships
    the pack in cond[0][1]["proj_feat_pack"]; Trellis2Conditioning doesn't set it."""
    if not conditioning:
        return None
    entry = conditioning[0]
    if not isinstance(entry, (list, tuple)) or len(entry) < 2 or not isinstance(entry[1], dict):
        return None
    return entry[1].get("proj_feat_pack")


def _conditioning_set_extras(conditioning, extras: dict):
    """Return a copy of `conditioning` with `extras` merged into each entry's
    dict — same shallow-copy pattern ControlNetApplyAdvanced uses. The dicts
    are copied so we don't mutate upstream conditioning."""
    out = []
    for entry in conditioning:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
            new_dict = entry[1].copy()
            new_dict.update(extras)
            out.append([entry[0], new_dict])
        else:
            out.append(entry)
    return out


class Trellis2ShapeStage(IO.ComfyNode):
    """Sets up the first shape-stage sampling pass: extracts sparse coords from
    the dense structure voxel produced by VaeDecodeStructureTrellis2, builds an
    empty sparse latent, and attaches per-stage metadata to the conditioning so
    the model reads it via extra_conds at sample time. For the second shape pass
    (post-upsample), use Trellis2UpsampleStage instead — it combines the cascade
    and the second-pass stage setup."""
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2ShapeStage",
            display_name="Trellis2 Shape Stage",
            category="model/conditioning/trellis",
            inputs=[
                IO.Conditioning.Input("positive"),
                IO.Conditioning.Input("negative"),
                IO.Voxel.Input(
                    "voxel",
                    tooltip="Dense structure voxel from VaeDecodeStructureTrellis2.",
                ),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ]
        )

    @classmethod
    def execute(cls, positive, negative, voxel):
        decoded = voxel.data.unsqueeze(1)
        coords = torch.argwhere(decoded.bool())[:, [0, 2, 3, 4]].int()
        coord_resolution = int(decoded.shape[-1])

        # Dispatch based on the upstream voxel resolution, mirroring upstream's
        # pipeline_type → ss_res table:
        #   coord_res == 32 → first cascade shape pass OR pure-512 pipeline
        #                     (img2shape_512 + shape_512 proj stage, 512 DINO).
        #   coord_res >  32 → pure-1024 non-cascade pipeline
        #                     (img2shape + shape_1024 proj stage, 1024 DINO).
        if coord_resolution <= 32:
            mode = "shape_generation_512"
            stage = "shape_512"
        else:
            mode = "shape_generation"
            stage = "shape_1024"

        batch_size, counts, max_tokens = infer_batched_coord_layout(coords)
        latent = torch.zeros(batch_size, 32, max_tokens, 1)

        extras = {
            "trellis2_generation_mode": mode,
            "trellis2_coords": coords,
            "trellis2_coord_counts": counts,
            "trellis2_coord_resolution": coord_resolution,
        }
        proj_pack = _proj_pack_from_conditioning(positive)
        if proj_pack is not None:
            extras["trellis2_proj_feats"] = compute_stage_proj_feats(
                proj_pack, stage, coords=coords, coord_resolution=coord_resolution,
            )
        positive_out = _conditioning_set_extras(positive, extras)
        negative_out = _conditioning_set_extras(negative, extras)
        out_latent = {"samples": latent, "coords": coords, "coord_counts": counts,
                      "coord_resolution": coord_resolution, "type": "trellis2",
                      "model_frame": "y_up" if proj_pack is not None else "z_up"}
        return IO.NodeOutput(positive_out, negative_out, out_latent)


class Trellis2TextureStage(IO.ComfyNode):
    """Sets up the texture-stage sampling pass. Reads coords / coord_counts /
    coord_resolution and the shape_slat (the per-voxel shape latent) from the
    incoming shape_latent dict — set there by Trellis2ShapeStage or
    Trellis2UpsampleStage. Builds an empty sparse latent at the same coord
    layout and attaches per-stage metadata to the conditioning."""
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2TextureStage",
            display_name="Trellis2 Texture Stage",
            category="model/conditioning/trellis",
            inputs=[
                IO.Conditioning.Input("positive"),
                IO.Conditioning.Input("negative"),
                IO.Latent.Input("shape_latent"),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ]
        )

    @classmethod
    def execute(cls, positive, negative, shape_latent):
        channels = 32
        coords = shape_latent["coords"]
        coord_resolution = shape_latent.get("coord_resolution")

        batch_size, counts, max_tokens = infer_batched_coord_layout(coords)

        shape_slat = shape_latent["samples"]
        if shape_slat.ndim == 4:
            shape_slat, _ = flatten_batched_sparse_latent(shape_slat, coords, counts)

        latent = torch.zeros(batch_size, channels, max_tokens, 1)
        proj_pack = _proj_pack_from_conditioning(positive)
        model_frame = shape_latent.get("model_frame",
                                       "y_up" if proj_pack is not None else "z_up")
        extras = {
            "trellis2_generation_mode": "texture_generation",
            "trellis2_coords": coords,
            "trellis2_coord_counts": counts,
            "trellis2_shape_slat": shape_slat,
            "trellis2_model_frame": model_frame,
            "trellis2_coord_resolution": coord_resolution,
        }
        if proj_pack is not None and coord_resolution is not None:
            extras["trellis2_proj_feats"] = compute_stage_proj_feats(
                proj_pack, "tex_1024", coords=coords, coord_resolution=coord_resolution,
            )

        positive_out = _conditioning_set_extras(positive, extras)
        negative_out = _conditioning_set_extras(negative, extras)
        out_latent = {"samples": latent, "type": "trellis2", "coords": coords, "coord_counts": counts,
                      "model_frame": shape_latent.get("model_frame",
                                                       "y_up" if proj_pack is not None else "z_up")}
        if coord_resolution is not None:
            out_latent["coord_resolution"] = coord_resolution
        return IO.NodeOutput(positive_out, negative_out, out_latent)


class Trellis2TextureGuide(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2TextureGuide",
            display_name="Trellis2 Texture Guide",
            category="model/conditioning/trellis",
            description="Guides the SDForcer texture model with the materials of the Pixal3D conditioning image: the side "
                        "of the mesh the image shows is kept close to them and the rest is generated. Sampling the output "
                        "latent also pulls that side towards the image; sample the Trellis2 Texture Stage latent instead "
                        "to skip that.",
            inputs=[
                IO.Conditioning.Input("positive"),
                IO.Conditioning.Input("negative"),
                IO.Latent.Input("latent", tooltip="Texture stage latent."),
                IO.Mesh.Input("mesh", tooltip="Mesh decoded from the texture stage's shape latent."),
                IO.Vae.Input("vae", tooltip="Trellis2 texture VAE with the encoder included."),
                IO.Image.Input("albedo", tooltip="Base color of the conditioning image."),
                IO.Image.Input("metallic"),
                IO.Image.Input("roughness"),
                IO.Mask.Input("mask", tooltip="Foreground of the conditioning image, cropped like it; only fully opaque pixels are trusted."),
                IO.Int.Input("rays_per_pixel", default=1, min=1, max=4,
                             tooltip="Rays traced per image pixel along each axis (2 = 2x2) to find the surface the image shows. Surface "
                                     "voxels finer than the pixels (1536) are partly missed by one ray per pixel, which leaves a fine "
                                     "grid pattern in the texture; 2 sees nearly all of them."),
                IO.Int.Input("shell_voxels", default=0, min=0, max=16,
                             tooltip="Also guide the surface voxels up to this many voxels behind the surface the image shows, the "
                                     "whole surface layer the mesh reads its colors from (0 = only the voxels the rays enter first)."),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ]
        )

    @classmethod
    def execute(cls, positive, negative, latent, mesh, vae, albedo, metallic, roughness, mask, rays_per_pixel, shell_voxels):
        device = comfy.model_management.get_torch_device()
        intermediate = comfy.model_management.intermediate_device()
        latent_res = int(latent["coord_resolution"])
        res = latent_res * 16
        trellis_vae = vae.first_stage_model
        if trellis_vae.txt_enc is None:
            raise ValueError("Trellis2 Texture Guide needs a texture VAE that includes the encoder.")
        proj_pack = _proj_pack_from_conditioning(positive)
        num_views = int(proj_pack.get("num_views", 1))
        transforms = proj_pack["transform_matrix"][::num_views]
        angles = proj_pack["camera_angle_x"][::num_views]
        mesh_scale = proj_pack["mesh_scale"].reshape(-1)

        size = texture_guide.IMAGE_RESOLUTION
        maps = torch.cat([albedo[..., :3], metallic[..., :1], roughness[..., :1]], dim=-1).movedim(-1, 1)
        if maps.shape[-2:] != (size, size):
            maps = F.interpolate(maps, size=(size, size), mode="bilinear", align_corners=False)
        alpha = mask.reshape(-1, 1, *mask.shape[-2:])
        if alpha.shape[-2:] != (size, size):
            alpha = comfy.utils.common_upscale(alpha, size, size, "lanczos", "disabled").reshape(-1, 1, size, size)
        # alpha >= 254 / 255, eroded 5x5
        trusted = -F.max_pool2d(-(alpha * 255 >= 253.5).float(), 5, 1, 2)[:, 0] > 0.5

        latent_channels = tex_slat_format.latent_channels
        token_items = split_batched_coords(latent["coords"], latent["coord_counts"])
        guides, guided_coords, guided_pbr = [], [], []
        for i, token_coords in enumerate(token_items):
            c = i % transforms.shape[0]
            camera = (transforms[c], angles[c], mesh_scale[c % mesh_scale.numel()])
            vertices, faces, *_ = get_mesh_batch_item(mesh, i)
            _prepare_gpu_mesh_processing(device, res ** 3 // 8 + 2 * 1024 ** 3)
            voxels = texture_guide.surface_voxels(vertices.to(device), faces.to(device), res)
            visible = texture_guide.visible_voxels(voxels, res, *camera, trusted[c % trusted.shape[0]].to(device), rays=rays_per_pixel, shell=shell_voxels)
            if not visible.any():
                # latent, seen fraction and boundary distance all zero
                guides.append(torch.zeros(token_coords.shape[0], latent_channels + 2, device=intermediate))
                continue
            seen = voxels[visible]
            pbr = texture_guide.sample_view(seen, res, *camera, maps[c % maps.shape[0]]).clamp(0, 1)
            pbr = torch.cat([pbr, torch.ones_like(pbr[:, :1])], dim=-1)
            vae.prepare_decode(latent["samples"].shape, memory_required=_sparse_vae_decode_memory(seen.shape[0], vae.vae_dtype))
            z = trellis_vae.encode_tex(torch.cat([torch.zeros_like(seen[:, :1]), seen], dim=1).int(), pbr.to(vae.vae_dtype))
            guides.append(texture_guide.guide_channels(tex_slat_format.process_in(z.feats.float()), z.coords[:, 1:], voxels, visible,
                                                       token_coords[:, 1:].to(device), res, latent_res).to(intermediate))
            guided_coords.append(torch.cat([torch.full_like(seen[:, :1], i), seen], dim=1).to(intermediate))
            guided_pbr.append(pbr.to(intermediate))

        # injection (SDForcer rho_lo 0.1, rho_hi 0.3, to the last step): the sampler blends the noised guide latent
        # into a token with weight (rho - 0.1) / 0.2, clamped to [0, 1]
        samples = torch.zeros_like(latent["samples"])
        noise_mask = torch.ones_like(samples[:, :1])
        for i, guide in enumerate(guides):
            samples[i, :, :guide.shape[0], 0] = guide[:, :latent_channels].T
            noise_mask[i, 0, :guide.shape[0], 0] = 1 - ((guide[:, latent_channels] - 0.1) / 0.2).clamp(0, 1)
        extras = {"trellis2_texture_guide": torch.cat(guides)}
        out_latent = {**latent, "samples": samples, "noise_mask": noise_mask}
        # the guided voxels (batch index + coords) and their materials, for Trellis2 Texture Guide Re-encode
        positive_extras = {**extras, "trellis2_texture_guide_voxels": (guided_coords, guided_pbr)}
        return IO.NodeOutput(_conditioning_set_extras(positive, positive_extras), _conditioning_set_extras(negative, extras), out_latent)


class Trellis2TextureGuideReencode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Trellis2TextureGuideReencode",
            display_name="Trellis2 Texture Guide Re-encode",
            category="model/latent/trellis",
            description="Writes the materials of the conditioning image onto the voxels the texture guide guides in a sampled "
                        "texture and encodes the whole surface again, so the guided side is encoded with the rest of the "
                        "surface around it.",
            inputs=[
                IO.Conditioning.Input("positive", tooltip="Positive conditioning from the Trellis2 Texture Guide (its guided voxels)."),
                IO.Latent.Input("samples", tooltip="Sampled texture latent."),
                ShapeSubdivides.Input("shape_subdivides"),
                IO.Vae.Input("vae", tooltip="Trellis2 texture VAE with the encoder included."),
                IO.Int.Input("reencode_rounds", default=1, min=1, max=16,
                             tooltip="Encodes this many times: each extra round decodes the latent and moves the guided side's latent "
                                     "by the difference between the encodings of the target and of that decode, which brings back part "
                                     "of the detail one encode loses (eyes). About 1 s per extra round at 1536; 3 gets most of it."),
            ],
            outputs=[IO.Latent.Output()],
        )

    @classmethod
    def execute(cls, positive, samples, shape_subdivides, vae, reencode_rounds):
        device = comfy.model_management.get_torch_device()
        trellis_vae = vae.first_stage_model
        if trellis_vae.txt_enc is None:
            raise ValueError("Trellis2 Texture Guide Re-encode needs a texture VAE that includes the encoder.")
        guided_voxels = positive[0][1].get("trellis2_texture_guide_voxels")
        if guided_voxels is None:
            raise ValueError("Trellis2 Texture Guide Re-encode needs the positive conditioning from Trellis2 Texture Guide.")
        guided_coords, guided_pbr = guided_voxels
        res = int(samples["coord_resolution"]) * 16
        token_items = split_batched_coords(samples["coords"], samples["coord_counts"])
        key = lambda c: ((c[:, 0].long() * res + c[:, 1]) * res + c[:, 2]) * res + c[:, 3]

        feats, coords = flatten_batched_sparse_latent(samples["samples"], samples["coords"], samples["coord_counts"])
        feats, coords = feats.to(device), coords.to(device)
        subs = [_move_sparse_tensor_uncached(sub, device) for sub in shape_subdivides]
        vae.prepare_decode(samples["samples"].shape, memory_required=_sparse_vae_decode_memory(subs[-1].feats.shape[0], vae.vae_dtype))
        decode = lambda f: trellis_vae.decode_tex_slat(SparseTensor(feats=tex_slat_format.process_out(f), coords=coords).to(vae.vae_dtype), subs)
        voxel = decode(feats)
        pbr = voxel.feats.float().clamp(0, 1)
        voxel_keys, order = torch.sort(key(voxel.coords))
        for seen, seen_pbr in zip(guided_coords, guided_pbr):
            seen_keys = key(seen.to(device))
            pos = torch.searchsorted(voxel_keys, seen_keys).clamp(max=voxel_keys.shape[0] - 1)
            match = voxel_keys[pos] == seen_keys
            pbr[order[pos[match]]] = seen_pbr.to(device)[match]
        token_keys = key(coords)

        def encode(pbr):
            # normalized latent of each token row, and which rows have surface voxels
            z = trellis_vae.encode_tex(voxel.coords.int(), pbr.to(vae.vae_dtype))
            z_keys, z_order = torch.sort(key(z.coords))
            pos = torch.searchsorted(z_keys, token_keys).clamp(max=z_keys.shape[0] - 1)
            return tex_slat_format.process_in(z.feats[z_order[pos]].float()), z_keys[pos] == token_keys

        target, has_voxels = encode(pbr)
        feats = torch.where(has_voxels[:, None], target, feats)
        if len(guided_coords) > 0:
            guided_coords = torch.cat(guided_coords).to(device)
            guided = has_voxels & torch.isin(token_keys, key(torch.cat([guided_coords[:, :1], guided_coords[:, 1:] // 16], dim=1)))
            for _ in range(reencode_rounds - 1):
                feats[guided] += target[guided] - encode(decode(feats).feats.float().clamp(0, 1))[0][guided]

        out = samples["samples"].clone()
        start = 0
        for i, token_coords in enumerate(token_items):
            out[i, :, :token_coords.shape[0], 0] = feats[start:start + token_coords.shape[0]].T.to(out)
            start += token_coords.shape[0]
        return IO.NodeOutput({**samples, "samples": out})


class SupraTexMaterialDecode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SupraTexMaterialDecode",
            display_name="SUPRA-Tex Material Decode",
            category="model/conditioning/trellis",
            description="Decodes the SUPRA-Tex material latent into the albedo and the metallic and roughness maps. Sample it "
                        "with Qwen-Image-2.1 and the SUPRA-Tex material LoRA (1 step, cfg 1), conditioned with Text Encode "
                        "Qwen Image 2.1 on the RGBA object image with targets 2 and the material prompt.",
            inputs=[
                IO.Latent.Input("samples"),
                IO.Vae.Input("vae", tooltip="Qwen-Image-2.1 VAE."),
            ],
            outputs=[
                IO.Image.Output(display_name="albedo"),
                IO.Image.Output(display_name="metallic"),
                IO.Image.Output(display_name="roughness"),
            ],
        )

    @classmethod
    def execute(cls, samples, vae):
        latent = samples["samples"]
        albedo = vae.decode(latent[:, :, 0])[..., :3]
        mra = vae.decode(latent[:, :, 1])
        return IO.NodeOutput(albedo, mra[..., 0:1].expand(-1, -1, -1, 3), mra[..., 1:2].expand(-1, -1, -1, 3))


class EmptyTrellis2LatentStructure(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="EmptyTrellis2LatentStructure",
            display_name="Empty Trellis2 Latent Structure",
            category="model/latent/trellis",
            inputs=[
                IO.Int.Input("batch_size", default=1, min=1, max=4096, tooltip="The number of latent images in the batch."),
            ],
            outputs=[
                IO.Latent.Output(),
            ]
        )
    @classmethod
    def execute(cls, batch_size):
        in_channels = 32
        resolution = 16
        latent = torch.zeros(batch_size, in_channels, resolution, resolution, resolution)
        return IO.NodeOutput({"samples": latent, "type": "trellis2"})

def _dinov3_patches_to_2d(tokens, image_size, patch_size=16):
    h_p = w_p = image_size // patch_size
    n_patches = h_p * w_p
    n_reg = tokens.shape[1] - 1 - n_patches
    if n_reg < 0 or tokens.shape[1] != 1 + n_reg + n_patches:
        raise ValueError(
            f"_dinov3_patches_to_2d: got {tokens.shape[1]} tokens, expected "
            f"1 (CLS) + N_reg + {h_p}*{w_p}={n_patches} patches at image_size={image_size}, "
            f"patch_size={patch_size}. Inferred N_reg={n_reg} which is invalid."
        )
    start = 1 + n_reg
    patches = tokens[:, start:start + n_patches]
    return patches.transpose(1, 2).reshape(tokens.shape[0], -1, h_p, w_p).contiguous()


def _dino_encode_batch(clip_vision_model, image, out_device, *, want_patches=False):
    """Encode an already-preprocessed image through DINOv3 at 512 and 1024.

    Expects `image` to be a comfy IMAGE tensor [B, H, W, 3] of squared composites
    (from ImageCropToMask). Returns batched global tokens; with want_patches also
    the 2D patch grids and the per-item BCHW composites that the Pixal3D NAF path needs."""
    image = image[..., :3]
    batch_size = image.shape[0]
    comfy.model_management.load_model_gpu(clip_vision_model.patcher)

    cond_512_list, cond_1024_list = [], []
    patches_512_list, patches_1024_list = [], []
    ml_512_list, ml_1024_list = [], []
    composite_list = []
    for b in range(batch_size):
        item = image[b].movedim(-1, -3).unsqueeze(0).contiguous().float().clamp(0, 1)
        c512 = _dinov3_encode(clip_vision_model, item, 512, want_patches=want_patches)
        c1024 = _dinov3_encode(clip_vision_model, item, 1024, want_patches=want_patches)
        if want_patches:
            cond_512_list.append(c512["tokens"].to(out_device))
            cond_1024_list.append(c1024["tokens"].to(out_device))
            patches_512_list.append(c512["patches_2d"].to(out_device))
            patches_1024_list.append(c1024["patches_2d"].to(out_device))
            ml_512_list.append(c512["ml_maps"].to(out_device))
            ml_1024_list.append(c1024["ml_maps"].to(out_device))
            composite_list.append(item)
        else:
            cond_512_list.append(c512.to(out_device))
            cond_1024_list.append(c1024.to(out_device))

    out = {
        "batch_size": batch_size,
        "global_512": torch.cat(cond_512_list, dim=0),
        "global_1024": torch.cat(cond_1024_list, dim=0),
    }
    if want_patches:
        out["patches_512"] = torch.cat(patches_512_list, dim=0)
        out["patches_1024"] = torch.cat(patches_1024_list, dim=0)
        out["ml_512"] = torch.cat(ml_512_list, dim=0)
        out["ml_1024"] = torch.cat(ml_1024_list, dim=0)
        out["composites"] = composite_list
    return out

def _naf_upsample(naf_model, lr_feat, composites, image_size, naf_target, out_device, compute_device):
    """NAF-upsample each item's DINO patch grid to naf_target, guided by its composite."""
    if naf_model is None:
        return None
    comfy.model_management.load_model_gpu(naf_model)
    inner = naf_model.model
    model_dtype = next(inner.parameters()).dtype
    out = torch.empty((len(composites), lr_feat.shape[1], *naf_target), device=out_device, dtype=model_dtype)
    for i, c in enumerate(composites):
        img_i = comfy.utils.common_upscale(c, image_size, image_size, "lanczos", "disabled").to(compute_device, model_dtype)
        lr_i = lr_feat[i:i + 1].to(compute_device, model_dtype)
        inner(img_i, lr_i, naf_target, output=out[i:i + 1])
    return out


def _build_pixal3d_conditioning(clip_vision_model, image, transform_matrix, camera_angle_x, mesh_scale, num_views=1):
    """Per-item inputs hold B*num_views entries with each object's views consecutive; mesh_scale holds B."""
    naf_model = clip_vision_model.naf
    out_device = comfy.model_management.intermediate_device()
    compute_device = comfy.model_management.get_torch_device()

    cond = _dino_encode_batch(clip_vision_model, image, out_device, want_patches=True)
    batch_size = cond["batch_size"] // num_views
    fm_512_dino, fm_1024_dino = cond["patches_512"], cond["patches_1024"]
    composite_list = cond["composites"]

    # NAF HR targets per stage: shape_512=512, shape_1024=512, tex_1024=1024
    hr_shape_512  = _naf_upsample(naf_model, fm_512_dino,  composite_list, 512,  (512, 512), out_device, compute_device)
    hr_shape_1024 = _naf_upsample(naf_model, fm_1024_dino, composite_list, 1024, (512, 512), out_device, compute_device)
    hr_tex_1024   = _naf_upsample(naf_model, fm_1024_dino, composite_list, 1024, (1024, 1024), out_device, compute_device)

    # CLS + register tokens averaged over each object's views
    global_512 = cond["global_512"].unflatten(0, (batch_size, num_views)).mean(dim=1)
    global_1024 = cond["global_1024"].unflatten(0, (batch_size, num_views)).mean(dim=1)

    proj_pack = {
        "stages": {
            "ss":         {"feature_map": fm_512_dino,    "feature_map_hr": None,         "image_resolution": 512},
            "shape_512":  {"feature_map": fm_512_dino,    "feature_map_hr": hr_shape_512, "image_resolution": 512,  "ml_maps": cond["ml_512"]},
            "shape_1024": {"feature_map": fm_1024_dino,   "feature_map_hr": hr_shape_1024,"image_resolution": 1024, "ml_maps": cond["ml_1024"]},
            "tex_1024":   {"feature_map": fm_1024_dino,   "feature_map_hr": hr_tex_1024,  "image_resolution": 1024, "ml_maps": cond["ml_1024"]},
        },
        "transform_matrix": transform_matrix.to(out_device),
        "camera_angle_x": camera_angle_x.to(out_device),
        "mesh_scale": mesh_scale.to(out_device),
        "num_views": num_views,
        "patch_size": 16,
    }

    # global_512 -> SS/shape_512 cross-attn; global_1024 -> shape_1024/tex_1024.
    ss_proj_feats = compute_stage_proj_feats(
        proj_pack, "ss", dense_grid_resolution=16, batch_size=batch_size,
        device=compute_device,
    )
    base_extras = {
        "embeds": global_1024, "proj_feat_pack": proj_pack,
        "trellis2_proj_feats": ss_proj_feats,
    }
    neg_extras = {
        "embeds": torch.zeros_like(global_1024), "proj_feat_pack": proj_pack,
        "trellis2_proj_feats": ss_proj_feats,
    }
    positive = [[global_512, base_extras]]
    negative = [[torch.zeros_like(global_512), neg_extras]]
    return IO.NodeOutput(positive, negative)


class Pixal3DConditioning(IO.ComfyNode):

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Pixal3DConditioning",
            display_name="Pixal3D Conditioning",
            category="model/conditioning/trellis",
            inputs=[
                IO.ClipVision.Input("clip_vision_model", tooltip="DINOv3 ViT-L/16 ClipVision."),
                IO.Image.Input("image", tooltip="Preprocessed image from ImageCropToMask (pad_factor=1.1 for Pixal3D)."),
                IO.Float.Input(
                    "camera_angle_x", display_name="fov",
                    default=49.13, min=1.0, max=170.0, step=0.01,
                    tooltip="Horizontal FOV in degrees. Wire a MoGeGeometryToFOV "
                            "(axis='horizontal', unit='degrees') for a per-image FoV (matches upstream default).",
                ),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
            ],
        )

    @classmethod
    def execute(cls, clip_vision_model, image, camera_angle_x) -> IO.NodeOutput:
        batch_size = image.shape[0]
        # distance_from_fov: grid_point (-1, 0, 0) projects to pixel (0, image_resolution-1).
        # FOV widget is in degrees for UX; trig + downstream projection expect radians.
        camera_angle_x = math.radians(float(camera_angle_x))
        distance = 0.5 / math.tan(camera_angle_x / 2.0)
        cam_angle_t = torch.full((batch_size,), camera_angle_x)
        dist_t = torch.full((batch_size,), distance)
        T = build_proj_transform_matrix(dist_t, batch_size, dist_t.device)
        return _build_pixal3d_conditioning(clip_vision_model, image, T, cam_angle_t, torch.ones(batch_size))


_VIEW_AZIMUTHS = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
_VIEW_PAD = 1.1  # unit cube spans 1/1.1 of the frame, upstream's example rig


def _orbit_camera_to_world(azimuths_deg, elevations_deg, distance):
    """Z-up orbit cameras looking at the origin; azimuth 0 / elevation 0 is the front view."""
    az = torch.deg2rad(torch.tensor(azimuths_deg, dtype=torch.float32))
    el = torch.deg2rad(torch.tensor(elevations_deg, dtype=torch.float32))
    back = torch.stack([torch.sin(az) * torch.cos(el), -torch.cos(az) * torch.cos(el), torch.sin(el)], dim=-1)
    right = torch.stack([torch.cos(az), torch.sin(az), torch.zeros_like(az)], dim=-1)
    c2w = torch.eye(4).repeat(az.shape[0], 1, 1)
    c2w[:, :3, :3] = torch.stack([right, torch.cross(back, right, dim=-1), back], dim=-1)
    c2w[:, :3, 3] = back * distance
    return c2w


class Pixal3DMultiViewConditioning(IO.ComfyNode):
    """Fixed orbit rig: front, left, back and right views 90 degrees apart, used as framed."""

    @classmethod
    def define_schema(cls):
        views = [IO.Image.Input(name, optional=True,
                                tooltip=f"Square view of the object's {name} side, with alpha or on a black background, "
                                        "framed like the rig: the object spans about 1/1.1 of the frame at its widest, "
                                        "the same scale in every view. The first connected view (front, left, back, "
                                        "right order) is the front the mesh is posed to.")
                 for name in _VIEW_AZIMUTHS]
        return IO.Schema(
            node_id="Pixal3DMultiViewConditioning",
            display_name="Pixal3D Multi-View Conditioning",
            category="model/conditioning/trellis",
            inputs=[IO.ClipVision.Input("clip_vision_model", tooltip="DINOv3 ViT-L/16 ClipVision with bundled NAF weights."),
                    IO.Float.Input("fov", default=20.0, min=1.0, max=170.0, step=0.01, round=False,
                                   tooltip="Horizontal FOV in degrees of the views as framed: 20 for rig renders and most "
                                           "multi-view generators, or MoGeGeometryToFOV on one of the views for photos.")]
                   + views,
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
            ],
        )

    @classmethod
    def execute(cls, clip_vision_model, fov, front=None, left=None, back=None, right=None) -> IO.NodeOutput:
        views = {"front": front, "left": left, "back": back, "right": right}
        names = [name for name in _VIEW_AZIMUTHS if views[name] is not None]
        if not names:
            raise ValueError("Pixal3DMultiViewConditioning needs at least one view")
        batch_size = views[names[0]].shape[0]
        num_views = len(names)
        # the first connected view is the front (upstream re-bases the rig onto view 0; on an orbit that is an azimuth shift)
        if names[0] != "front":
            logging.warning(f"Pixal3DMultiViewConditioning: no front view, the mesh will be posed with the {names[0]} view as its front")
        azimuths = [_VIEW_AZIMUTHS[name] - _VIEW_AZIMUTHS[names[0]] for name in names]
        items = []
        for b in range(batch_size):
            for name in names:
                view = views[name][b % views[name].shape[0]][None]
                if view.shape[-1] == 4:
                    view = view[..., :3] * view[..., 3:4]
                if view.shape[1:3] != (1024, 1024):
                    view = comfy.utils.common_upscale(view.movedim(-1, 1), 1024, 1024, "lanczos", "disabled").movedim(1, -1)
                items.append(view)
        fov = math.radians(fov)
        c2w = _orbit_camera_to_world(azimuths, [0.0] * num_views, _VIEW_PAD * 0.5 / math.tan(fov / 2.0))
        return _build_pixal3d_conditioning(clip_vision_model, torch.cat(items, dim=0), c2w.repeat(batch_size, 1, 1),
                                           torch.full((batch_size * num_views,), fov), torch.ones(batch_size),
                                           num_views=num_views)


class Trellis2Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            Trellis2Conditioning,
            Pixal3DConditioning,
            Pixal3DMultiViewConditioning,
            Trellis2ShapeStage,
            EmptyTrellis2LatentStructure,
            Trellis2TextureStage,
            Trellis2TextureGuide,
            Trellis2TextureGuideReencode,
            SupraTexMaterialDecode,
            VaeDecodeTextureTrellis,
            VaeDecodeShapeTrellis,
            VaeDecodeStructureTrellis2,
            Trellis2UpsampleStage,
        ]


async def comfy_entrypoint() -> Trellis2Extension:
    return Trellis2Extension()
