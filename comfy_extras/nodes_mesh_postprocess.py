import torch
import numpy as np
import math
from typing_extensions import override
from comfy_api.latest import ComfyExtension, IO, Types
import copy
import comfy.utils
import comfy.model_management
from server import PromptServer
from comfy_extras.mesh3d.postprocess.qem_decimate import QEMConfig, qem_simplify, qem_cluster_decimate, _compute_vertex_normals, _connected_labels, _kitchen_op
from comfy_extras.mesh3d.postprocess.remesh import remesh_narrow_band_dc, _point_tri_closest
from comfy_extras.nodes_save_3d import get_mesh_batch_item, pack_variable_mesh_batch
from comfy_extras.nodes_camera import camera_list, _xyz
from comfy_extras.mesh3d.lighting import (
    environment_contribution,
    light_contribution,
    light_info_lights,
    normalize_environment,
    normalize_light,
    PhysicalSurface,
)
from comfy_extras.mesh3d.raycast import any_hit_rays_bvh as _any_hit_rays_bvh
from comfy_extras.nodes_images import linear_to_srgb, srgb_to_linear
from comfy_extras.mesh3d.uv_unwrap import mesh as _uv_mesh
from comfy_extras.mesh3d.uv_unwrap import segment as _uv_seg
from comfy_extras.mesh3d.uv_unwrap import parameterize as _uv_param
from comfy_extras.mesh3d.uv_unwrap import pack as _uv_pack
import logging
import time
from tqdm import tqdm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import scipy.ndimage as ndi


def _mesh_face_count(mesh):
    if mesh.face_counts is not None:
        return sum(int(count) for count in mesh.face_counts)
    if isinstance(mesh.faces, list):
        return sum(int(faces.shape[0]) for faces in mesh.faces)
    return int(mesh.faces.numel() // 3)


def _prepare_gpu_mesh_processing(device, memory_required):
    comfy.model_management.free_memory(
        int(memory_required) + comfy.model_management.minimum_inference_memory(),
        device,
    )


def paint_mesh_with_voxels(mesh, voxel_coords, voxel_colors, resolution):
    """Paint a mesh using nearest-neighbor colors from a sparse voxel field."""
    device = comfy.model_management.vae_offload_device()

    origin = torch.tensor([-0.5, -0.5, -0.5], device=device)
    voxel_size = 1.0 / resolution

    voxel_pos = voxel_coords.to(device).float() * voxel_size + origin
    verts = mesh.vertices.to(device).squeeze(0)
    voxel_colors = voxel_colors.to(device)

    voxel_pos_np = voxel_pos.cpu().numpy()
    verts_np = verts.cpu().numpy()

    tree = cKDTree(voxel_pos_np)
    _, nearest_idx_np = tree.query(verts_np, k=1, workers=-1)

    nearest_idx = torch.from_numpy(nearest_idx_np).long().to(voxel_colors.device)
    v_colors = voxel_colors[nearest_idx]
    # Voxel field may carry full PBR; vertex colors use only base_color RGB.
    if v_colors.shape[-1] > 3:
        v_colors = v_colors[:, :3]

    srgb_colors = v_colors.clamp(0, 1)

    # to Linear RGB (required for GLTF)
    linear_colors = torch.pow(srgb_colors, 2.2)

    final_colors = linear_colors.unsqueeze(0)

    out_mesh = copy.deepcopy(mesh)
    out_mesh.vertex_colors = final_colors

    return out_mesh


def paint_mesh_default_colors(mesh):
    out_mesh = copy.copy(mesh)
    vertex_count = mesh.vertices.shape[1]
    out_mesh.vertex_colors = mesh.vertices.new_zeros((1, vertex_count, 3))
    return out_mesh


class PaintMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="PaintMesh",
            display_name="Paint Mesh",
            category="3d/mesh",
            description="Paints each mesh vertex with its nearest voxel color from the input voxel field.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Voxel.Input("voxel_colors")
            ],
            outputs=[
                IO.Mesh.Output("mesh"),
            ]
        )

    @classmethod
    def execute(cls, mesh, voxel_colors):
        voxels = voxel_colors
        coords = voxels.data
        colors = voxels.voxel_colors
        resolution = voxels.resolution

        if coords.shape[0] == 0:
            return IO.NodeOutput(paint_mesh_default_colors(mesh))

        mesh_batch_size = mesh.vertices.shape[0]

        if coords.shape[-1] == 4 and mesh_batch_size > 1:
            batch_idx = coords[:, 0].long()
            voxel_coords = coords[:, 1:]
            mesh_batch_size = mesh.vertices.shape[0]

            out_verts, out_faces, out_colors = [], [], []
            for i in range(mesh_batch_size):
                sel = batch_idx == i
                item_coords = voxel_coords[sel]
                item_colors = colors[sel]
                item_vertices, item_faces, *_ = get_mesh_batch_item(mesh, i)
                item_mesh = Types.MESH(vertices=item_vertices.unsqueeze(0), faces=item_faces.unsqueeze(0))

                if item_coords.shape[0] == 0:
                    painted = paint_mesh_default_colors(item_mesh)
                else:
                    painted = paint_mesh_with_voxels(item_mesh, item_coords, item_colors, resolution=resolution)

                out_verts.append(painted.vertices.squeeze(0))
                out_faces.append(painted.faces.squeeze(0))
                out_colors.append(painted.vertex_colors.squeeze(0))

            out_mesh = pack_variable_mesh_batch(out_verts, out_faces, out_colors)
            return IO.NodeOutput(out_mesh)

        if coords.shape[-1] == 4:
            coords = coords[:, 1:]

        out_mesh = paint_mesh_with_voxels(mesh, coords, colors, resolution=resolution)
        return IO.NodeOutput(out_mesh)


def _rasterize_uv_barycentric(faces_np, uvs_np, texture_size):
    """Rasterize the mesh in UV space (tiled point-in-triangle, pure torch). Returns per-texel
    face index [H,W], barycentric coords [H,W,3] and coverage mask [H,W], on the torch device.
    Interpolate any per-vertex attribute from these with _interp_vertex_attr."""
    dev = comfy.model_management.get_torch_device()
    H = W = int(texture_size)
    face_idx = torch.zeros((H, W), dtype=torch.long, device=dev)
    bary = torch.zeros((H, W, 3), device=dev)
    cov = torch.zeros((H, W), dtype=torch.bool, device=dev)
    if faces_np.shape[0] == 0:
        return face_idx, bary, cov

    uvs = torch.from_numpy(np.ascontiguousarray(uvs_np, dtype=np.float32)).to(dev)
    faces = torch.from_numpy(np.ascontiguousarray(faces_np).astype(np.int64)).to(dev)

    # GL convention: window coord = uv * resolution, coverage tested at texel centre.
    tri_uv = (uvs * float(W))[faces]              # [F,3,2]
    x0, y0 = tri_uv[:, 0, 0], tri_uv[:, 0, 1]
    x1, y1 = tri_uv[:, 1, 0], tri_uv[:, 1, 1]
    x2, y2 = tri_uv[:, 2, 0], tri_uv[:, 2, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    nondegen = denom.abs() > 1e-20

    xmin = torch.minimum(torch.minimum(x0, x1), x2).floor().clamp_(0, W - 1).long()
    xmax = torch.maximum(torch.maximum(x0, x1), x2).ceil().clamp_(0, W - 1).long()
    ymin = torch.minimum(torch.minimum(y0, y1), y2).floor().clamp_(0, H - 1).long()
    ymax = torch.maximum(torch.maximum(y0, y1), y2).ceil().clamp_(0, H - 1).long()

    # Tile so point-in-triangle only runs over the triangles whose bbox hits the tile.
    TILE = 64
    eps = 1e-6
    for ty in range(0, H, TILE):
        ty_end = min(ty + TILE, H)
        for tx in range(0, W, TILE):
            tx_end = min(tx + TILE, W)
            tri_mask = (nondegen & (xmin < tx_end) & (xmax >= tx)
                        & (ymin < ty_end) & (ymax >= ty))
            if not tri_mask.any():
                continue
            idx = torch.nonzero(tri_mask, as_tuple=True)[0]
            ys = torch.arange(ty, ty_end, dtype=torch.float32, device=dev) + 0.5
            xs = torch.arange(tx, tx_end, dtype=torch.float32, device=dev) + 0.5
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")            # [th,tw]
            sx0, sy0 = x0[idx][:, None, None], y0[idx][:, None, None]
            sx1, sy1 = x1[idx][:, None, None], y1[idx][:, None, None]
            sx2, sy2 = x2[idx][:, None, None], y2[idx][:, None, None]
            sden = denom[idx][:, None, None]
            b0 = ((sy1 - sy2) * (xx - sx2) + (sx2 - sx1) * (yy - sy2)) / sden
            b1 = ((sy2 - sy0) * (xx - sx2) + (sx0 - sx2) * (yy - sy2)) / sden
            b2 = 1.0 - b0 - b1
            inside = (b0 >= -eps) & (b1 >= -eps) & (b2 >= -eps)       # [K,th,tw]
            if not inside.any():
                continue
            hit = inside.any(dim=0)                                    # [th,tw]
            sel = inside.int().argmax(dim=0)                           # [th,tw] first covering local tri
            bsel = torch.stack([b0.gather(0, sel[None]).squeeze(0),
                                b1.gather(0, sel[None]).squeeze(0),
                                b2.gather(0, sel[None]).squeeze(0)], dim=-1)   # [th,tw,3]
            face_idx[ty:ty_end, tx:tx_end][hit] = idx[sel][hit]      # slice is a view → writes through
            bary[ty:ty_end, tx:tx_end][hit] = bsel[hit]
            cov[ty:ty_end, tx:tx_end] |= hit

    return face_idx, bary, cov


def _interp_vertex_attr(attr_v, faces, face_idx, bary, mask):
    """Interpolate a per-vertex attribute [N,C] into a [H,W,C] map via a rasterized
    (face_idx, bary, mask). Uncovered texels stay zero."""
    H, W = mask.shape
    out = torch.zeros((H, W, attr_v.shape[1]), device=attr_v.device, dtype=attr_v.dtype)
    if mask.any():
        vtri = attr_v[faces[face_idx[mask]]]                          # [K,3,C]
        out[mask] = (bary[mask][:, :, None] * vtri).sum(1)
    return out


def _bake_position_map(verts_np, faces_np, uvs_np, texture_size):
    """Barycentric-interpolate a per-vertex vec3 (world position, or any vec3 e.g. normals)
    at each covered texel. Returns (attr_map [H,W,3] float32, mask [H,W] bool)."""
    dev = comfy.model_management.get_torch_device()
    H = W = int(texture_size)
    if faces_np.shape[0] == 0:
        return np.zeros((H, W, 3), dtype=np.float32), np.zeros((H, W), dtype=bool)

    face_idx, bary, mask = _rasterize_uv_barycentric(faces_np, uvs_np, texture_size)
    verts = torch.from_numpy(np.ascontiguousarray(verts_np, dtype=np.float32)).to(dev)
    faces = torch.from_numpy(np.ascontiguousarray(faces_np).astype(np.int64)).to(dev)
    attr = _interp_vertex_attr(verts, faces, face_idx, bary, mask)
    del face_idx, bary, verts, faces
    return attr.cpu().numpy(), mask.cpu().numpy()


def _trilinear_sample_sparse(positions, voxel_coords_np, color_np, resolution):
    """Normalized trilinear over a SPARSE voxel field (only occupied corners of the 8,
    renormalized; matches official o_voxel.to_glb but without dense-volume zero-bleed).
    Returns (vals [K,C] float64, ok [K] bool); ok=False where no corner is occupied."""
    R = int(resolution)
    origin = -0.5
    voxel_size = 1.0 / R
    # Cell-CENTER convention: coord c sits at origin+(c+0.5)*voxel_size (matches
    # official grid_sample_3d); the -0.5 puts integer gc on centres so the 8 corners
    # bracket the query (omitting it bleeds colour at boundaries/thin features).
    gc = (positions.astype(np.float64) - origin) / voxel_size - 0.5
    base = np.floor(gc).astype(np.int64)
    frac = gc - base

    vc = voxel_coords_np.astype(np.int64)
    occ_keys = (vc[:, 0] * R + vc[:, 1]) * R + vc[:, 2]
    order = np.argsort(occ_keys)
    occ_sorted = occ_keys[order]

    K = positions.shape[0]
    C = color_np.shape[1]
    acc = np.zeros((K, C), dtype=np.float64)
    wsum = np.zeros((K, 1), dtype=np.float64)
    for dx in (0, 1):
        wx = frac[:, 0] if dx else 1.0 - frac[:, 0]
        for dy in (0, 1):
            wy = frac[:, 1] if dy else 1.0 - frac[:, 1]
            for dz in (0, 1):
                wz = frac[:, 2] if dz else 1.0 - frac[:, 2]
                cx = base[:, 0] + dx
                cy = base[:, 1] + dy
                cz = base[:, 2] + dz
                inb = (cx >= 0) & (cx < R) & (cy >= 0) & (cy < R) & (cz >= 0) & (cz < R)
                key = (cx * R + cy) * R + cz
                ins = np.clip(np.searchsorted(occ_sorted, key), 0, len(occ_sorted) - 1)
                matched = inb & (occ_sorted[ins] == key)
                idx = order[ins]                              # garbage where !matched
                w = np.where(matched, wx * wy * wz, 0.0)[:, None]
                acc += w * color_np[idx]                      # w=0 cancels garbage rows
                wsum += w
    ok = wsum[:, 0] > 1e-8
    vals = np.zeros((K, C), dtype=np.float64)
    vals[ok] = acc[ok] / wsum[ok]
    return vals, ok


def _trilinear_sample_sparse_gpu(positions, voxel_coords_np, color_np, resolution):
    """GPU port of `_trilinear_sample_sparse`. Returns (vals [K,C] float32, ok [K] bool)."""
    dev = comfy.model_management.get_torch_device()
    R = int(resolution)
    origin = -0.5
    voxel_size = 1.0 / R
    index_dtype = torch.int32 if R ** 3 <= torch.iinfo(torch.int32).max else torch.int64
    P = torch.from_numpy(np.ascontiguousarray(positions)).to(dev).float()
    VC = torch.from_numpy(np.ascontiguousarray(voxel_coords_np)).to(device=dev, dtype=index_dtype)
    col = torch.from_numpy(np.ascontiguousarray(color_np)).to(dev).float()
    K, C = P.shape[0], col.shape[1]
    M = VC.shape[0]
    # Cell-CENTER convention (see NumPy path): -0.5 to bracket the query.
    gc = (P - origin) / voxel_size - 0.5
    base = torch.floor(gc).to(index_dtype)
    frac = gc - base.float()
    key = (VC[:, 0] * R + VC[:, 1]) * R + VC[:, 2]
    skey, order = key.sort()
    acc = torch.zeros((K, C), device=dev)
    wsum = torch.zeros((K, 1), device=dev)
    for dx in (0, 1):
        wx = frac[:, 0] if dx else 1.0 - frac[:, 0]
        for dy in (0, 1):
            wy = frac[:, 1] if dy else 1.0 - frac[:, 1]
            for dz in (0, 1):
                wz = frac[:, 2] if dz else 1.0 - frac[:, 2]
                cx = base[:, 0] + dx
                cy = base[:, 1] + dy
                cz = base[:, 2] + dz
                inb = (cx >= 0) & (cx < R) & (cy >= 0) & (cy < R) & (cz >= 0) & (cz < R)
                qk = (cx * R + cy) * R + cz
                ins = torch.searchsorted(skey, qk).clamp(max=M - 1)
                matched = inb & (skey[ins] == qk)
                idx = order[ins]                              # garbage where !matched
                w = torch.where(matched, wx * wy * wz, torch.zeros_like(wx))[:, None]
                weighted = col[idx]
                weighted.mul_(w)                              # w=0 cancels garbage rows
                acc.add_(weighted)
                wsum += w
    ok = wsum[:, 0] > 1e-8
    vals = torch.zeros((K, C), device=dev)
    vals[ok] = acc[ok] / wsum[ok].clamp_min(1e-8)
    return vals.cpu().numpy(), ok.cpu().numpy()


# Above this many grid-scan stragglers, the O(N·M) GPU brute force (and its chunk loop)
# is slower than a one-off cKDTree build, so the nearest fallback defers them to cKDTree.
_BRUTE_NEAREST_MAX = 8192


def _nearest_voxel_sample_gpu(positions, voxel_coords_np, color_np, resolution):
    """GPU nearest-occupied-voxel lookup via sorted-key grid scan. Returns (vals [K,C]
    float32, found [K] bool); `found` is False for stragglers left to the caller's cKDTree."""
    dev = comfy.model_management.get_torch_device()
    R = int(resolution)
    index_dtype = torch.int32 if R ** 3 <= torch.iinfo(torch.int32).max else torch.int64
    P = torch.from_numpy(np.ascontiguousarray(positions)).to(dev).float()
    VC = torch.from_numpy(np.ascontiguousarray(voxel_coords_np)).to(device=dev, dtype=index_dtype)
    col = torch.from_numpy(np.ascontiguousarray(color_np)).to(dev).float()
    M, K = VC.shape[0], P.shape[0]
    key = (VC[:, 0] * R + VC[:, 1]) * R + VC[:, 2]
    skey, order = key.sort()

    def _search(idx, radius):
        """Nearest occupied voxel within ±radius cells, for query subset P[idx]."""
        Ps = P[idx]
        # Cell-CENTER convention: nearest coord = round((p+0.5)*R-0.5) (matches official).
        rc = ((Ps + 0.5) * R - 0.5).round().to(index_dtype)
        n = idx.shape[0]
        bd = torch.full((n,), 1e30, device=dev)
        bi = torch.zeros(n, dtype=torch.long, device=dev)
        fnd = torch.zeros(n, dtype=torch.bool, device=dev)
        rng = range(-radius, radius + 1)
        for dx in rng:
            for dy in rng:
                for dz in rng:
                    cc = rc + torch.tensor([dx, dy, dz], dtype=index_dtype, device=dev)
                    inb = ((cc >= 0) & (cc < R)).all(1)
                    qk = (cc[:, 0] * R + cc[:, 1]) * R + cc[:, 2]
                    ins = torch.searchsorted(skey, qk).clamp(max=M - 1)
                    match = inb & (skey[ins] == qk)
                    dd = (((cc.float() + 0.5) / R - 0.5 - Ps) ** 2).sum(1)
                    upd = match & (dd < bd)
                    bd = torch.where(upd, dd, bd)
                    bi = torch.where(upd, order[ins], bi)
                    fnd |= match
        return bi, fnd

    def _brute_nearest(idx):
        """Exact nearest occupied voxel for the few grid-scan stragglers, chunked GPU
        brute force (avoids a seconds-long cKDTree build over all M voxels)."""
        Ps = P[idx]                                        # [N,3] world
        N = Ps.shape[0]
        vox_pos = (VC.float() + 0.5) / R - 0.5             # [M,3] voxel centres
        best_d = torch.full((N,), 1e30, device=dev)
        best_j = torch.zeros(N, dtype=torch.long, device=dev)
        # Bound the N×chunk matrix to ~64M elements.
        chunk = max(1, (1 << 26) // max(1, N))
        for s in range(0, M, chunk):
            vc = vox_pos[s:s + chunk]                      # [B,3]
            dd = (Ps[:, None, :] - vc[None, :, :]).pow(2).sum(-1)  # [N,B]
            md, mj = dd.min(1)
            upd = md < best_d
            best_d = torch.where(upd, md, best_d)
            best_j = torch.where(upd, mj + s, best_j)
        return best_j

    all_idx = torch.arange(K, device=dev)
    best_i = torch.zeros(K, dtype=torch.long, device=dev)
    found = torch.zeros(K, dtype=torch.bool, device=dev)
    # Pass 1: radius 1 over everything; Pass 2: radius 4 on misses; Pass 3: brute force.
    bi1, fnd1 = _search(all_idx, 1)
    best_i[all_idx] = bi1
    found[all_idx] = fnd1
    miss = torch.nonzero(~found, as_tuple=True)[0]
    if miss.numel() > 0:
        bi2, fnd2 = _search(miss, 4)
        best_i[miss] = bi2
        found[miss] = fnd2
    # Pass 3: stragglers >4 cells from any voxel. A handful → GPU brute force; many
    # (coarse mesh, texels far from the voxel shell) → leave unfound for the caller's
    # cKDTree, since brute force is O(N·M) and its chunk loop blows up at large N.
    miss2 = torch.nonzero(~found, as_tuple=True)[0]
    if 0 < miss2.numel() <= _BRUTE_NEAREST_MAX:
        best_i[miss2] = _brute_nearest(miss2)
        found[miss2] = True
    vals = col[best_i]
    return vals.cpu().numpy(), found.cpu().numpy()


def _sample_voxel_attrs_per_texel(position_map, mask, voxel_coords, voxel_colors, resolution):
    """Sample all voxel attribute channels at every masked texel. Returns (H,W,C)
    float32 in [0,1] (C = feature width: 3 color, 6 PBR). Normalized trilinear over
    occupied voxels (matches official), nearest fallback where all 8 corners empty."""
    H, W, _ = position_map.shape
    color_np = voxel_colors.detach().cpu().numpy().astype(np.float32)
    C = color_np.shape[-1]
    out = np.zeros((H, W, C), dtype=np.float32)
    if not mask.any():
        return out

    coords_np = voxel_coords.detach().cpu().numpy()
    valid_positions = position_map[mask]

    def _nearest(query):
        # Grid scan + small-N brute tail (on the compute device). Only a large count of far
        # stragglers (coarse mesh, or a surface off the voxel shell) is left unfound → resolve
        # those with one cKDTree, since GPU brute force is O(N·M) and blows up at large N.
        vals, found = _nearest_voxel_sample_gpu(query, coords_np, color_np, resolution)
        if not found.all():
            origin = np.array([-0.5, -0.5, -0.5], dtype=np.float32)
            voxel_size = 1.0 / float(resolution)
            voxel_pos = (coords_np.astype(np.float32) + 0.5) * voxel_size + origin
            tree = cKDTree(voxel_pos)
            _, nearest_idx = tree.query(query[~found], k=1, workers=-1)
            vals[~found] = color_np[nearest_idx]
        return vals

    try:
        vals, ok = _trilinear_sample_sparse_gpu(valid_positions, coords_np, color_np, resolution)
    except Exception as e:
        comfy.model_management.raise_non_oom(e)  # only fall back on OOM; surface real errors
        logging.warning(f"[BakeTextureFromVoxel] GPU trilinear ran out of memory ({e}); falling back to CPU")
        vals, ok = _trilinear_sample_sparse(valid_positions, coords_np, color_np, resolution)
    if not ok.all():
        vals[~ok] = _nearest(valid_positions[~ok])  # no occupied neighbour
    np.clip(vals, 0.0, 1.0, out=vals)
    out[mask] = vals
    return out


def _msb_int64(x):
    """floor(log2(x)) elementwise for int64 x >= 1 (bit-search, no float)."""
    r = torch.zeros_like(x)
    xx = x.clone()
    for s in (32, 16, 8, 4, 2, 1):
        sh = xx >> s
        m = sh > 0
        r = torch.where(m, r + s, r)
        xx = torch.where(m, sh, xx)
    return r


def _morton_expand21(v):
    """Spread the low 21 bits of v across every 3rd bit (for a 63-bit Morton code)."""
    v = v & 0x1fffff
    v = (v | (v << 32)) & 0x1f00000000ffff
    v = (v | (v << 16)) & 0x1f0000ff0000ff
    v = (v | (v << 8))  & 0x100f00f00f00f00f
    v = (v | (v << 4))  & 0x10c30c30c30c30c3
    v = (v | (v << 2))  & 0x1249249249249249
    return v


def _build_triangle_bvh(tri):
    """BVH over `tri` [F,3,3] for the *_bvh queries: comfy-kitchen's ("ck", with its query ops) when its CUDA
    backend runs on `tri`, else pure torch."""
    ops = [_kitchen_op(name, tri) for name in ("mesh_bvh", "closest_point_on_mesh", "closest_hit_on_mesh")]
    if None not in ops:
        return {"ck": ops[0](tri.contiguous()), "closest_point": ops[1], "closest_hit": ops[2]}
    return _torch_triangle_bvh(tri)


def _torch_triangle_bvh(tri):
    """Linear BVH (Karras 2012) over triangle AABBs, pure torch, no external deps
    (the cuMesh approach, in torch). Internal nodes 0..T-2; leaves encoded LEAF+i,
    leaf i holds triangle order[i]. Returns dict(LEAF, left, right, nmin, nmax over
    2T entries, order, T)."""
    dev = tri.device
    T = tri.shape[0]
    amin = tri.amin(1)
    amax = tri.amax(1)
    cent = (amin + amax) * 0.5
    lo = cent.amin(0)
    hi = cent.amax(0)
    span = (hi - lo).clamp_min(1e-12)
    q = (((cent - lo) / span).clamp(0, 1) * float((1 << 21) - 1)).long()
    morton = (_morton_expand21(q[:, 0]) << 2 | _morton_expand21(q[:, 1]) << 1 | _morton_expand21(q[:, 2])).long()
    order_long = torch.argsort(morton)
    msort = morton[order_long]
    order = order_long.to(torch.int32)

    # delta(i,j): common-prefix length of (morton, index) keys of leaves i,j (index
    # breaks ties so duplicate codes still split); -1 if OOB.
    def delta(i, j):
        ok = (j >= 0) & (j < T)
        jj = j.clamp(0, T - 1)
        x = msort[i] ^ msort[jj]
        same = x == 0
        cp = torch.where(same, torch.full_like(x, 63), 62 - _msb_int64(x.clamp_min(1)))
        xi = i ^ jj
        cpi = torch.where(xi == 0, torch.full_like(x, 32), 31 - _msb_int64(xi.clamp_min(1)))
        return torch.where(ok, cp + torch.where(same, cpi, torch.zeros_like(cp)), torch.full_like(x, -1))

    I = torch.arange(T - 1, dtype=torch.int32, device=dev)
    dplus = delta(I, I + 1)
    dminus = delta(I, I - 1)
    direction = torch.where(dplus >= dminus, torch.ones_like(I), -torch.ones_like(I))
    dmin = torch.minimum(dplus, dminus)
    # range length: exponential probe then binary search
    lmax = torch.full_like(I, 2)
    while True:
        cond = delta(I, I + lmax * direction) > dmin
        if not bool(cond.any()):
            break
        lmax = torch.where(cond, lmax * 2, lmax)
        if int(lmax.max()) > 2 * T:
            break
    l = torch.zeros_like(I)
    t = lmax.clone()
    while True:
        t = t // 2
        if int(t.max()) == 0:
            break
        cond = delta(I, I + (l + t) * direction) > dmin
        l = torch.where(cond, l + t, l)
    j = I + l * direction
    first = torch.minimum(I, j)
    last = torch.maximum(I, j)
    # split position: binary search on delta within [first, last]
    dnode = delta(first, last)
    s = torch.zeros_like(I)
    div = torch.full_like(I, 2)
    rng = last - first
    while True:
        step = (rng + div - 1) // div
        cond = delta(first, (first + s + step).clamp(max=T - 1)) > dnode
        s = torch.where(cond, s + step, s)
        if int(step.max()) <= 1:
            cond1 = delta(first, (first + s + 1).clamp(max=T - 1)) > dnode
            s = torch.where(cond1, s + 1, s)
            break
        div = div * 2
    gamma = first + s
    LEAF = T
    left = torch.where(gamma == first, LEAF + gamma, gamma)
    right = torch.where(gamma + 1 == last, LEAF + gamma + 1, gamma + 1)

    del cent, lo, hi, span, q, morton, order_long
    del I, dplus, dminus, direction, dmin, lmax, cond, l, t, j
    del first, last, dnode, s, div, rng, step, cond1, gamma
    delta = None
    msort = None

    # node AABBs: leaves seeded, internal unioned bottom-up (~log2(T) passes; cap is a backstop).
    nmin = torch.empty((2 * T, 3), device=dev)
    nmax = torch.empty((2 * T, 3), device=dev)
    nmin[LEAF:] = amin[order]
    nmax[LEAF:] = amax[order]
    del amin, amax
    setm = torch.zeros(2 * T, dtype=torch.bool, device=dev)
    setm[LEAF:] = True
    for _ in range(128):
        need = ~setm[:T - 1]
        if not bool(need.any()):
            break
        idx = torch.nonzero(need, as_tuple=True)[0]
        ii = idx[setm[left[idx]] & setm[right[idx]]]
        if ii.numel() == 0:
            break
        nmin[ii] = torch.minimum(nmin[left[ii]], nmin[right[ii]])
        nmax[ii] = torch.maximum(nmax[left[ii]], nmax[right[ii]])
        setm[ii] = True
    return dict(LEAF=LEAF, left=left, right=right, nmin=nmin, nmax=nmax, order=order, T=T)


def _closest_points_on_mesh_bvh(Q, tri, bvh, max_stack=64, return_face=False):
    """Exact closest surface point per query: comfy-kitchen's, else per-query BVH stack traversal
    (nearest-child-first) in pure torch. Returns [N,3], or (points [N,3], face_idx [N])
    when return_face=True (face_idx indexes `tri`). `max_stack` bounds the torch stack
    (= tree height); overflow is counted+warned, not silently wrong."""
    if "ck" in bvh:
        _, bestp, bestf = bvh["closest_point"](bvh["ck"], Q.contiguous())
        return (bestp, bestf) if return_face else bestp
    dev = Q.device
    N = Q.shape[0]
    LEAF = bvh['LEAF']
    nmin = bvh['nmin']
    nmax = bvh['nmax']
    left = bvh['left']
    right = bvh['right']
    order = bvh['order']
    stack = torch.full((N, max_stack), -1, dtype=torch.int32, device=dev)
    sp = torch.ones(N, dtype=torch.long, device=dev)
    stack[:, 0] = 0
    best = torch.full((N,), 1e30, device=dev)
    bestp = Q.clone()
    bestf = torch.full((N,), -1, dtype=torch.long, device=dev)
    active = torch.arange(N, device=dev)
    overflow = 0

    def aabb_d2(node, q):
        d = (nmin[node] - q).clamp_min(0) + (q - nmax[node]).clamp_min(0)
        return (d * d).sum(-1)

    while active.numel() > 0:
        a = active
        qa = Q[a]
        node = stack[a, sp[a] - 1]
        sp[a] = sp[a] - 1
        within = aabb_d2(node, qa) < best[a]
        isleaf = node >= LEAF
        lv = within & isleaf
        if bool(lv.any()):
            ga = a[lv]
            fidx = order[node[lv] - LEAF]                # triangle index of each leaf
            tt = tri[fidx]
            cp, d2 = _point_tri_closest(qa[lv], tt)
            upd = d2 < best[ga]
            gu = ga[upd]
            best[gu] = d2[upd]
            bestp[gu] = cp[upd]
            bestf[gu] = fidx[upd].long()
        iv = within & ~isleaf
        if bool(iv.any()):
            gi = a[iv]
            qi = qa[iv]
            lc = left[node[iv]]
            rc = right[node[iv]]
            dl = aabb_d2(lc, qi)
            dr = aabb_d2(rc, qi)
            near = torch.where(dl <= dr, lc, rc)
            far = torch.where(dl <= dr, rc, lc)
            s0 = sp[gi]
            stack[gi, s0.clamp(max=max_stack - 1)] = far
            sp[gi] = (s0 + 1).clamp(max=max_stack)
            s1 = sp[gi]
            overflow += int((s1 >= max_stack).sum())
            stack[gi, s1.clamp(max=max_stack - 1)] = near
            sp[gi] = (s1 + 1).clamp(max=max_stack)
        active = a[sp[a] > 0]
    if overflow:
        logging.warning(f"[back-project] BVH stack overflow on {overflow} pushes "
                        f"(max_stack={max_stack}); a few texels may be slightly off — "
                        f"raise max_stack if this is large.")
    if return_face:
        return bestp, bestf
    return bestp


def _back_project_positions(position_map, mask, ref_v, ref_f, max_query_res=1024):
    """Snap covered texels onto the reference mesh's true surface (no cumesh/scipy/trimesh) so
    the voxel field is sampled at full detail, not along flat triangle chords. Returns a new
    position_map.
"""
    if not mask.any():
        return position_map

    dev = comfy.model_management.get_torch_device()
    rv = ref_v.detach().to(dev).float()
    rf = ref_f.detach().to(device=dev, dtype=torch.int32)
    tri = rv[rf]
    bvh = _build_triangle_bvh(tri)
    del rv, rf

    H, W, _ = position_map.shape
    stride = max(1, int(math.ceil(max(H, W) / float(max_query_res))))
    if stride == 1 or not mask[::stride, ::stride].any():
        out = position_map.copy()
        query = torch.from_numpy(np.ascontiguousarray(position_map[mask], dtype=np.float32)).to(dev)
        closest = _closest_points_on_mesh_bvh(query, tri, bvh).cpu().numpy().astype(position_map.dtype)
        del query, tri, bvh
        out[mask] = closest
        return out

    # Low-res correction, then bilinear upsample to full resolution.
    pos_lo = position_map[::stride, ::stride]
    mask_lo = mask[::stride, ::stride]
    Hl, Wl = mask_lo.shape
    corr_lo = np.zeros((Hl, Wl, 3), dtype=np.float32)
    query = torch.from_numpy(np.ascontiguousarray(pos_lo[mask_lo], dtype=np.float32)).to(dev)
    closest = _closest_points_on_mesh_bvh(query, tri, bvh).cpu().numpy().astype(np.float32)
    del query, tri, bvh
    corr_lo[mask_lo] = closest - pos_lo[mask_lo].astype(np.float32)
    inds = ndi.distance_transform_edt(~mask_lo, return_distances=False, return_indices=True)
    corr_lo = corr_lo[tuple(inds)]                                # extrapolate into gutter (nearest)
    corr = torch.nn.functional.interpolate(
        torch.from_numpy(np.ascontiguousarray(corr_lo)).permute(2, 0, 1)[None].to(dev),
        size=(H, W), mode="bilinear", align_corners=False,
    )[0].permute(1, 2, 0).cpu().numpy()
    out = position_map.copy()
    out[mask] = position_map[mask] + corr[mask]
    return out


def _ray_tri_intersect(o, d, tri, tmin, tmax, cull_backface=False):
    """Möller-Trumbore per (ray, triangle) pair. Returns (hit [N], t [N]) where t is the ray
    parameter and hit means the meeting is in (tmin, tmax). With cull_backface, drops faces whose
    outward (winding) normal points along the ray — i.e. only keep surfaces facing the origin."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    e1, e2 = b - a, c - a
    p = torch.cross(d, e2, dim=-1)
    det = (e1 * p).sum(-1)
    inv = 1.0 / torch.where(det.abs() < 1e-20, torch.full_like(det, 1e-20), det)
    tvec = o - a
    u = (tvec * p).sum(-1) * inv
    q = torch.cross(tvec, e1, dim=-1)
    v = (d * q).sum(-1) * inv
    t = (e2 * q).sum(-1) * inv
    hit = (det.abs() > 1e-20) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > tmin) & (t < tmax)
    if cull_backface:
        hit = hit & ((torch.cross(e1, e2, dim=-1) * d).sum(-1) < 0)   # keep only front-facing
    return hit, t


def _closest_hit_rays_bvh(orig, dirs, tri, bvh, tmin=0.0, tmax=1e30, max_stack=64, cull_backface=False):
    """Nearest-hit ray cast over the BVH: comfy-kitchen's, else pure torch. Returns (t [N], face [N]
    long, -1 on miss; hit [N] bool) — the closest intersection in (tmin, tmax), pruning nodes past best_t."""
    if "ck" in bvh:
        t, face = bvh["closest_hit"](bvh["ck"], orig.contiguous(), dirs.contiguous(), tmin=float(tmin), tmax=float(tmax),
                                     cull_backface=cull_backface)
        return t, face, face >= 0
    dev = orig.device
    N = orig.shape[0]
    LEAF = bvh['LEAF']
    nmin, nmax = bvh['nmin'], bvh['nmax']
    left, right, order = bvh['left'], bvh['right'], bvh['order']
    inv = 1.0 / torch.where(dirs.abs() < 1e-20, torch.full_like(dirs, 1e-20), dirs)
    best_t = torch.full((N,), float(tmax), device=dev)
    best_f = torch.full((N,), -1, dtype=torch.long, device=dev)
    stack = torch.full((N, max_stack), -1, dtype=torch.int32, device=dev)
    sp = torch.ones(N, dtype=torch.long, device=dev)
    stack[:, 0] = 0
    active = torch.arange(N, device=dev)

    while active.numel() > 0:
        a = active
        node = stack[a, sp[a] - 1]
        sp[a] = sp[a] - 1
        t1 = (nmin[node] - orig[a]) * inv[a]
        t2 = (nmax[node] - orig[a]) * inv[a]
        tnear = torch.minimum(t1, t2).amax(-1)
        tfar = torch.maximum(t1, t2).amin(-1)
        within = (tfar >= tnear.clamp_min(tmin)) & (tfar >= tmin) & (tnear < best_t[a])   # prune past best
        isleaf = node >= LEAF
        lv = within & isleaf
        if bool(lv.any()):
            ga = a[lv]
            fidx = order[node[lv] - LEAF]
            h, t = _ray_tri_intersect(orig[ga], dirs[ga], tri[fidx], tmin, tmax, cull_backface)
            upd = h & (t < best_t[ga])
            gu = ga[upd]
            best_t[gu] = t[upd]
            best_f[gu] = fidx[upd].long()
        iv = within & ~isleaf
        if bool(iv.any()):
            gi = a[iv]
            s0 = sp[gi]
            stack[gi, s0.clamp(max=max_stack - 1)] = left[node[iv]].to(torch.int32)
            sp[gi] = (s0 + 1).clamp(max=max_stack)
            s1 = sp[gi]
            stack[gi, s1.clamp(max=max_stack - 1)] = right[node[iv]].to(torch.int32)
            sp[gi] = (s1 + 1).clamp(max=max_stack)
        active = a[sp[a] > 0]
    return best_t, best_f, best_f >= 0


def _onb(n):
    """Branchless orthonormal basis (t, b) around unit normals n [N,3]."""
    up = torch.where(n[..., 2:3].abs() < 0.999,
                     torch.tensor([0.0, 0.0, 1.0], device=n.device).expand_as(n),
                     torch.tensor([1.0, 0.0, 0.0], device=n.device).expand_as(n))
    t = torch.nn.functional.normalize(torch.cross(up, n, dim=-1), dim=-1, eps=1e-6)
    return t, torch.cross(n, t, dim=-1)


def _bake_ambient_occlusion(high_v, high_f, low_v_np, low_f_np, low_uv_np, low_n, resolution,
                            num_samples=64, max_distance=0.5, strength=1.0, bias=0.01,
                            ray_chunk=None, pbar=None, pbar_range=None):
    """Bake high-poly ambient occlusion into the low-poly's UV layout: per texel, cosine-weight
    a hemisphere of rays around the normal and cast them at the high-poly. AO = 1 - hit-fraction
    (cosine weighting makes the hit-fraction the estimator). Returns ao_img [H,W,3] in [0,1].

    ray_chunk caps rays cast at once (the per-chunk BVH stack is its dominant transient VRAM);
    None auto-sizes it to a slice of free VRAM — big chunks (fast) on large GPUs, small (safe)
    on small ones."""
    dev = comfy.model_management.get_torch_device()
    H = W = int(resolution)
    S = int(num_samples)
    if ray_chunk is None:
        # ~376 B/ray (int32 stack max_stack*4 + a few [N,3] ray buffers); spend a quarter of free
        # device memory. Speed saturates around 4M rays/chunk, so cap there (≈2 GB peak) rather than
        # grow memory for no gain; floor keeps tiny GPUs from thrashing into too many chunks.
        free = comfy.model_management.get_free_memory(dev)
        ray_chunk = int(min(1 << 22, max(1 << 20, (free * 0.25) / (num_samples * 4 + 200))))
    face_idx, bary_uv, mask = _rasterize_uv_barycentric(low_f_np, low_uv_np, resolution)
    if not mask.any():
        return np.ones((H, W, 3), dtype=np.float32)
    lf = torch.from_numpy(np.ascontiguousarray(low_f_np).astype(np.int64)).to(dev)
    lv = torch.from_numpy(np.ascontiguousarray(low_v_np, dtype=np.float32)).to(dev)
    low_n = low_n.to(dev).float()
    m = mask
    vtri = lf[face_idx[m]]                                                 # [K,3] vertex ids
    bsel = bary_uv[m]                                                      # [K,3]
    P = (bsel[:, :, None] * lv[vtri]).sum(1)                               # [K,3]
    Nl = torch.nn.functional.normalize((bsel[:, :, None] * low_n[vtri]).sum(1), dim=-1, eps=1e-6)

    hv = high_v.to(dev).float()
    hf = high_f.to(device=dev, dtype=torch.int32)
    tri = hv[hf]
    bvh = _build_triangle_bvh(tri)
    diag = float((hv.amax(0) - hv.amin(0)).norm().clamp_min(1e-6))
    biasw = max(1e-5, float(bias) * diag)
    tmax = float(max_distance) * diag

    # Back-project onto the high surface, then lift along the normal: the low-poly chord can sit
    # below the high surface, and casting from below floods false self-occlusion (dark blotches).
    bp = _closest_points_on_mesh_bvh(P, tri, bvh)
    origins = bp + Nl * biasw

    K = P.shape[0]
    T, B = _onb(Nl)
    occ = torch.zeros(K, device=dev)
    tex_per_chunk = max(1, int(ray_chunk) // max(1, S))
    n_chunks = max(1, (K + tex_per_chunk - 1) // tex_per_chunk)
    for ci, s in enumerate(range(0, K, tex_per_chunk)):
        e = min(s + tex_per_chunk, K)
        kk = e - s
        o, n, t, b = origins[s:e], Nl[s:e], T[s:e], B[s:e]
        r1 = torch.rand(kk, S, device=dev)
        r2 = torch.rand(kk, S, device=dev)
        sr = r1.sqrt()
        lz = r1.mul_(-1.0).add_(1.0).clamp_min_(0.0).sqrt_()             # sqrt(1-r1) (r1 dead after sr)
        ang = r2.mul_(2.0 * math.pi)                                      # in place (r2 dead)
        lx = ang.cos().mul_(sr)
        ly = ang.sin().mul_(sr)
        d = t[:, None, :] * lx[..., None]                                 # cosine-weighted hemisphere,
        d.addcmul_(b[:, None, :], ly[..., None])                          # fused d += b*ly
        d.addcmul_(n[:, None, :], lz[..., None])                          # fused d += n*lz  (no extra temps)
        d = torch.nn.functional.normalize(d.reshape(-1, 3), dim=-1, eps=1e-6)
        oo = o[:, None, :].expand(-1, S, -1).reshape(-1, 3)
        hit = _any_hit_rays_bvh(oo, d, tri, bvh, tmin=biasw, tmax=tmax)
        occ[s:e] = hit.reshape(kk, S).sum(1, dtype=torch.float32).div_(float(S))   # mean without a float copy
        if pbar is not None and pbar_range is not None:
            lo, hi = pbar_range
            pbar.update_absolute(lo + ((hi - lo) * (ci + 1)) // n_chunks, 1000)

    ao = occ.mul_(-float(strength)).add_(1.0).clamp_(0.0, 1.0)   # 1 - occ*strength, in place (occ is dead)
    out = torch.ones((H, W), device=dev)
    out[m] = ao
    out3 = np.repeat(out.cpu().numpy()[..., None], 3, axis=2)
    return _jfa_fill_gpu(np.ascontiguousarray(out3, dtype=np.float32), mask.cpu().numpy())


def _camera_basis(eye, center, up_hint):
    """Forward/right/up for a camera at `eye` looking at `center` (each [3])."""
    f = torch.nn.functional.normalize(center - eye, dim=-1, eps=1e-6)
    # Fall back to +Z up when looking near-vertical (f ∥ +Y would give a degenerate right vector).
    up = up_hint if float(torch.abs((f * up_hint).sum())) < 0.99 else torch.tensor([0.0, 0.0, 1.0], device=f.device)
    r = torch.nn.functional.normalize(torch.cross(f, up, dim=-1), dim=-1, eps=1e-6)
    return f, r, torch.cross(r, f, dim=-1)


def _apply_model_transform(values, transform, is_normal=False):
    def _vec(data):
        return values.new_tensor([data["x"], data["y"], data["z"]])

    scale = _vec(transform["scale"])
    position = _vec(transform["position"])
    quaternion = transform["quaternion"]
    x, y, z, w = (values.new_tensor(quaternion[key]) for key in ("x", "y", "z", "w"))
    rotation = torch.stack((
        torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w))),
        torch.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w))),
        torch.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))),
    ))
    if is_normal:
        return torch.nn.functional.normalize((values / scale) @ rotation.T, dim=-1, eps=1e-6)
    return (values * scale) @ rotation.T + position


def _sample_image01(img_hwc, uv01):
    """Bilinear-sample img [H,W,C] at uv01 [K,2] in [0,1] (u=x/col, v=y/row). Returns [K,C]."""
    g = (uv01 * 2.0 - 1.0).view(1, 1, -1, 2)
    s = torch.nn.functional.grid_sample(img_hwc.permute(2, 0, 1)[None].float(), g, mode="bilinear", align_corners=False, padding_mode="border")
    return s[0, :, 0, :].t()


def _pixel_rays(eye, f, r, u, fov, H, W, ortho_half, pixel):
    """(origins, unit dirs) [N,3] through the centres of the row-major pixel indices `pixel`, row 0 = +up.
    Perspective from `eye` with vertical `fov`, or with `ortho_half` parallel along `f` from the image plane
    at `eye`."""
    gy = (1.0 - ((pixel // W).float() + 0.5) / H * 2.0)[:, None]
    gx = (((pixel % W).float() + 0.5) / W * 2.0 - 1.0)[:, None]
    aspect = W / H
    if ortho_half is not None:
        o = eye + r * (gx * ortho_half * aspect) + u * (gy * ortho_half)
        return o, f[None, :].expand(pixel.shape[0], 3)
    tn = math.tan(0.5 * fov)
    d = torch.nn.functional.normalize(r * (gx * tn * aspect) + u * (gy * tn) + f, dim=-1, eps=1e-6)
    return eye[None, :].expand(pixel.shape[0], 3), d


def _view_rays(eye, f, r, u, fov, H, W, ortho_half=None, start=0, end=None):
    """_pixel_rays of the row-major pixels start..end (all H*W by default)."""
    pixel = torch.arange(start, H * W if end is None else end, device=eye.device)
    return _pixel_rays(eye, f, r, u, fov, H, W, ortho_half, pixel)


def _quad_neighbour_pixels(pixel, H, W):
    """The horizontal and vertical neighbours of each pixel in its 2x2 GPU quad (the previous pixel on an odd
    last row or column), the pixels dFdx and dFdy difference against."""
    row, col = pixel // W, pixel % W
    pair_col, pair_row = col ^ 1, row ^ 1
    pair_col = torch.where(pair_col < W, pair_col, (col - 1).clamp_min(0))
    pair_row = torch.where(pair_row < H, pair_row, (row - 1).clamp_min(0))
    return row * W + pair_col, pair_row * W + col


def _neighbour_barycentrics(corners, neighbour_rays):
    """Barycentrics, on each hit triangle's plane and extrapolated past its edges, of where each quad neighbour's
    ray meets that plane: the values a GPU evaluates the same triangle at for dFdx / dFdy."""
    face_normal = torch.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0], dim=-1)
    barycentrics = []
    for origin, direction in neighbour_rays:
        denom = (direction * face_normal).sum(-1)
        denom = torch.where(denom.abs() < 1e-12, torch.full_like(denom, 1e-12), denom)
        t = ((corners[:, 0] - origin) * face_normal).sum(-1) / denom
        barycentrics.append(_barycentric(origin + t[:, None] * direction, corners))
    return barycentrics


def _geometry_roughness(corners, normal_at, normal, neighbour_rays, view_basis):
    """three.js r186 geometryRoughness (lights_physical_fragment): the largest view-space component of
    max(abs(dFdx(n)), abs(dFdy(n))) of the non-perturbed normal, with the neighbours on the hit triangle."""
    variation = torch.zeros_like(normal)
    for bary in _neighbour_barycentrics(corners, neighbour_rays):
        variation = torch.maximum(variation, ((normal_at(bary) - normal) @ view_basis.T).abs())
    return variation.amax(-1)


def _wrap_texel(index, size, mode):
    """Texel indices addressed as GL does for a glTF wrap mode: REPEAT, CLAMP_TO_EDGE or MIRRORED_REPEAT."""
    if mode == GLTF_CLAMP_TO_EDGE:
        return index.clamp(0, size - 1)
    if mode == GLTF_MIRRORED_REPEAT:
        period = torch.remainder(index, 2 * size)
        return torch.where(period < size, period, 2 * size - 1 - period)
    return torch.remainder(index, size)


def _sample_level(level, uv, mode="bilinear", wrap=None):
    """Bilinear or nearest sample of one NCHW mip level at uv [K,2], [K,C]: every tap's texel index wrapped by the
    sampler's (wrapS, wrapT), so taps across an edge come from the opposite edge under REPEAT; clamped without
    a wrap."""
    image = level[0]
    _, height, width = image.shape
    wrap_s, wrap_t = wrap or (GLTF_CLAMP_TO_EDGE, GLTF_CLAMP_TO_EDGE)
    x, y = uv[:, 0] * width, uv[:, 1] * height
    if mode == "nearest":
        return image[:, _wrap_texel(y.floor().long(), height, wrap_t), _wrap_texel(x.floor().long(), width, wrap_s)].t()
    x, y = x - 0.5, y - 0.5
    x0, y0 = x.floor(), y.floor()
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.long(), y0.long()
    left, right = _wrap_texel(x0, width, wrap_s), _wrap_texel(x0 + 1, width, wrap_s)
    top, bottom = _wrap_texel(y0, height, wrap_t), _wrap_texel(y0 + 1, height, wrap_t)
    upper = image[:, top, left].t() * (1.0 - fx) + image[:, top, right].t() * fx
    lower = image[:, bottom, left].t() * (1.0 - fx) + image[:, bottom, right].t() * fx
    return upper * (1.0 - fy) + lower * fy


GLTF_NEAREST, GLTF_LINEAR = 9728, 9729
GLTF_NEAREST_MIPMAP_NEAREST, GLTF_LINEAR_MIPMAP_NEAREST = 9984, 9985
GLTF_NEAREST_MIPMAP_LINEAR, GLTF_LINEAR_MIPMAP_LINEAR = 9986, 9987
SAVE_GLB_FILTER = (GLTF_LINEAR, GLTF_LINEAR)


class _MipTextures:
    """Textures sampled as WebGL samples them with a glTF sampler's (minFilter, magFilter): a generateMipmap
    chain (each level the 2x2 average of the one above, down to 1 x 1), a level of detail log2 of the larger UV
    footprint of a pixel step in texels (GL spec 3.8.11), the magnification filter at or below level 0, and for
    the mipmap minification filters the nearest level or a blend of the two nearest. Without a filter, Save GLB's
    LINEAR / LINEAR. sRGB colour textures are decoded before mipmapping and filtering and sampled as linear, as
    WebGL does for three.js's SRGB8_ALPHA8 uploads. Chains are kept for one render."""

    def __init__(self, dev):
        self.dev = dev
        self.chains = {}

    def levels(self, texture, srgb=False):
        key = (id(texture), srgb)
        if key not in self.chains:
            level = texture.to(self.dev).float()[..., :3]
            level = (srgb_to_linear(level.clamp(0.0, 1.0)) if srgb else level).permute(2, 0, 1)[None]
            levels = [level]
            while max(level.shape[-2:]) > 1:
                size = (max(level.shape[-2] // 2, 1), max(level.shape[-1] // 2, 1))
                level = torch.nn.functional.interpolate(level, size=size, mode="area")
                levels.append(level)
            self.chains[key] = (texture, levels)
        return self.chains[key][1]

    def sample(self, texture, uv, wrap=None, uv_grad=None, texture_filter=None, srgb=False):
        min_filter, mag_filter = texture_filter or SAVE_GLB_FILTER
        levels = self.levels(texture, srgb)
        coords = torch.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0)
        mag_mode = "nearest" if mag_filter == GLTF_NEAREST else "bilinear"
        if uv_grad is None:
            return _sample_level(levels[0], coords, mag_mode, wrap)
        height, width = levels[0].shape[-2:]
        texels = uv.new_tensor([width, height])
        footprint = torch.maximum((uv_grad[0] * texels).norm(dim=-1), (uv_grad[1] * texels).norm(dim=-1))
        lod = torch.nan_to_num(torch.log2(footprint.clamp_min(1e-12)), nan=0.0, posinf=len(levels) - 1.0)
        out = torch.empty((uv.shape[0], levels[0].shape[1]), device=uv.device)
        nearest_mipmaps = (GLTF_NEAREST_MIPMAP_NEAREST, GLTF_NEAREST_MIPMAP_LINEAR)
        threshold = 0.5 if mag_filter != GLTF_NEAREST and min_filter in nearest_mipmaps else 0.0
        magnified = lod <= threshold
        if bool(magnified.any()):
            out[magnified] = _sample_level(levels[0], coords[magnified], mag_mode, wrap)
        minified = ~magnified
        if not bool(minified.any()):
            return out
        min_mode = "nearest" if min_filter in (GLTF_NEAREST, *nearest_mipmaps) else "bilinear"
        if min_filter in (GLTF_NEAREST, GLTF_LINEAR):
            out[minified] = _sample_level(levels[0], coords[minified], min_mode, wrap)
            return out
        lod = lod[minified].clamp(0.0, len(levels) - 1.0)
        if min_filter in (GLTF_NEAREST_MIPMAP_NEAREST, GLTF_LINEAR_MIPMAP_NEAREST):
            lod = (torch.ceil(lod + 0.5) - 1.0).clamp(0.0, len(levels) - 1.0)
        base = lod.floor().long()
        blend = (lod - base)[:, None]
        values = torch.empty((base.shape[0], levels[0].shape[1]), device=uv.device)
        minified_coords = coords[minified]
        for level in base.unique().tolist():
            sel = base == level
            near = _sample_level(levels[level], minified_coords[sel], min_mode, wrap)
            far = _sample_level(levels[min(level + 1, len(levels) - 1)], minified_coords[sel], min_mode, wrap)
            values[sel] = near + (far - near) * blend[sel]
        out[minified] = values
        return out


def _sample_texture(texture, uv, dev, wrap=None, sampler=None, uv_grad=None, texture_filter=None, srgb=False):
    """texture [H,W,C] at uv, decoded to linear first when `srgb`: through `sampler` (_MipTextures) with the UV
    derivatives and glTF filters when given, else bilinear from the full-size image."""
    if sampler is not None:
        return sampler.sample(texture, uv, wrap, uv_grad, texture_filter, srgb)
    texel = _sample_image01(texture.to(dev).float()[..., :3], _wrap_uv(uv, wrap) if wrap else uv)
    return srgb_to_linear(texel) if srgb else texel


def _render_view(tri, bvh, uv, faces, texture_hwc, eye, f, r, u, fov, H, W, ray_chunk=1 << 22,
                 vertex_colors=None, vertex_normals=None, render_normal=None, ortho_half=None, surface=None,
                 texture_filter=None):
    """Ray-cast render: each pixel shows its nearest-hit triangle. With `render_normal` [3,3], the normal in that
    basis (rows = output x, y, z) encoded n * 0.5 + 0.5: smooth `vertex_normals` if given, else the face normal
    facing the camera. Otherwise `texture_hwc` via interpolated UVs, else `vertex_colors`, else clay shaded by
    facing angle; `texture_filter` is the texture's glTF (minFilter, magFilter). A
    `surface(face, bary, ray_dir, footprint)` callable, when given, colours the hits instead;
    footprint is (the rays of each hit's dFdx / dFdy quad neighbours, the view basis rows r, u, f).
    Returns (img, hit_mask, depth)."""
    dev = tri.device
    o, d = _view_rays(eye, f, r, u, fov, H, W, ortho_half)
    mip_textures = _MipTextures(dev)
    img = torch.zeros((H * W, 3), device=dev)
    depth = torch.full((H * W,), float("inf"), device=dev)
    hit_all = torch.zeros(H * W, dtype=torch.bool, device=dev)
    for s in range(0, H * W, ray_chunk):
        e = min(s + ray_chunk, H * W)
        t_hit, face, hit = _closest_hit_rays_bvh(o[s:e], d[s:e], tri, bvh, tmin=1e-5, tmax=1e30)
        if bool(hit.any()):
            fh = face[hit].clamp_min(0)
            P = o[s:e][hit] + t_hit[hit, None] * d[s:e][hit]
            bary = _barycentric(P, tri[fh])
            local = torch.zeros((e - s, 3), device=dev)
            if surface is not None:
                pixel = torch.arange(s, e, device=dev)[hit]
                neighbours = [(o[i], d[i]) for i in _quad_neighbour_pixels(pixel, H, W)]
                local[hit] = surface(fh, bary, d[s:e][hit], (neighbours, torch.stack([r, u, f])))
            elif render_normal is not None:
                if vertex_normals is not None:
                    nrm = torch.nn.functional.normalize(
                        (bary[:, :, None] * vertex_normals[faces[fh]]).sum(1), dim=-1, eps=1e-6)
                else:                                              # face normal, oriented toward camera
                    nrm = torch.nn.functional.normalize(
                        torch.cross(tri[fh][:, 1] - tri[fh][:, 0], tri[fh][:, 2] - tri[fh][:, 0], dim=-1),
                        dim=-1, eps=1e-6)
                    nrm = torch.where((nrm * -d[s:e][hit]).sum(-1, keepdim=True) < 0, -nrm, nrm)
                local[hit] = (nrm @ render_normal.T * 0.5 + 0.5).clamp(0.0, 1.0)
            elif texture_hwc is not None and uv is not None:
                uvh = (bary[:, :, None] * uv[faces[fh]]).sum(1)
                pixel = torch.arange(s, e, device=dev)[hit]
                neighbours = [(o[i], d[i]) for i in _quad_neighbour_pixels(pixel, H, W)]
                uv_grad = [(b[:, :, None] * uv[faces[fh]]).sum(1) - uvh
                           for b in _neighbour_barycentrics(tri[fh], neighbours)]
                local[hit] = linear_to_srgb(mip_textures.sample(texture_hwc, uvh, uv_grad=uv_grad,
                                                                texture_filter=texture_filter, srgb=True))
            elif vertex_colors is not None:
                local[hit] = (bary[:, :, None] * vertex_colors[faces[fh]]).sum(1)
            else:
                # Neutral clay, headlight-shaded (|n·view|) so silhouette-plus-form reads, not a flat blob.
                fn = torch.nn.functional.normalize(
                    torch.cross(tri[fh][:, 1] - tri[fh][:, 0], tri[fh][:, 2] - tri[fh][:, 0], dim=-1),
                    dim=-1, eps=1e-6)
                ndl = (fn * -d[s:e][hit]).sum(-1).abs().clamp(0.15, 1.0)
                local[hit] = torch.tensor([0.72, 0.72, 0.72], device=dev) * ndl[:, None]
            img[s:e] = local
            dloc = torch.full((e - s,), float("inf"), device=dev)
            dloc[hit] = t_hit[hit]
            depth[s:e] = dloc
            hit_all[s:e] = hit
    return img.reshape(H, W, 3), hit_all.reshape(H, W), depth.reshape(H, W)


def _smooth_vertex_normals(vertices_np, faces_np, weld=True):
    """Area-weighted per-vertex normals (unit length), fully smooth, no vertex splitting."""
    tris = vertices_np[faces_np]                                  # (M, 3, 3)
    face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    if weld and vertices_np.shape[0]:
        # Group coincident positions (quantized to ~1e-5 of the bbox) into one shared normal.
        lo = vertices_np.min(0)
        inv_tol = 1.0 / (max(float((vertices_np.max(0) - lo).max()), 1e-9) * 1e-5)
        q = np.round((vertices_np - lo) * inv_tol).astype(np.int64)
        _, group = np.unique(q, axis=0, return_inverse=True)
        acc = np.zeros((int(group.max()) + 1, 3), dtype=np.float64)
        for k in range(3):
            np.add.at(acc, group[faces_np[:, k]], face_n)
        normals = acc[group]  # welded normal back to each vertex
    else:
        normals = np.zeros((vertices_np.shape[0], 3), dtype=np.float64)
        for k in range(3):
            np.add.at(normals, faces_np[:, k], face_n)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.where(lens > 1e-12, lens, 1.0)
    return normals.astype(np.float32)


def _compute_vertex_face_normals(vertices_np, faces_np, crease_angle=None):
    """Compute per-vertex normals, returning (vertices, faces_uint32, normals, remap).

    crease_angle is None (or >= 180) -> fully smooth normals; vertices/faces are
    returned unchanged and remap is None.

    Otherwise vertices are split along edges whose dihedral angle exceeds
    crease_angle (degrees) so hard creases stay sharp while smooth regions still
    interpolate. remap maps each output vertex back to its source index, so the
    caller can duplicate any per-vertex attributes (uvs / colors) to match."""
    faces_i = faces_np.astype(np.int64)
    if crease_angle is None or crease_angle >= 180.0:
        return (vertices_np, faces_i.astype(np.uint32),
                _smooth_vertex_normals(vertices_np, faces_i), None)

    M = faces_i.shape[0]
    tris = vertices_np[faces_i]
    face_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = np.linalg.norm(face_n, axis=1, keepdims=True)
    face_unit = face_n / np.where(areas > 1e-12, areas, 1.0)
    cos_thresh = math.cos(math.radians(crease_angle))

    # Union faces that share an edge whose dihedral angle is below the crease
    # threshold; each connected component becomes one smoothing group.
    parent = list(range(M))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_faces = {}
    for fi in range(M):
        a, b, c = int(faces_i[fi, 0]), int(faces_i[fi, 1]), int(faces_i[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            edge_faces.setdefault((u, v) if u < v else (v, u), []).append(fi)
    for fl in edge_faces.values():
        if len(fl) == 2 and float(np.dot(face_unit[fl[0]], face_unit[fl[1]])) >= cos_thresh:
            ra, rb = find(fl[0]), find(fl[1])
            if ra != rb:
                parent[ra] = rb

    # Emit one output vertex per (original vertex, smoothing group) pair.
    new_index = {}
    remap = []
    out_faces = np.empty((M, 3), dtype=np.int64)
    for fi in range(M):
        g = find(fi)
        for k in range(3):
            ov = int(faces_i[fi, k])
            key = (ov, g)
            ni = new_index.get(key)
            if ni is None:
                ni = len(remap)
                new_index[key] = ni
                remap.append(ov)
            out_faces[fi, k] = ni

    remap = np.asarray(remap, dtype=np.int64)
    normals = np.zeros((remap.shape[0], 3), dtype=np.float64)
    for k in range(3):
        np.add.at(normals, out_faces[:, k], face_n)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.where(lens > 1e-12, lens, 1.0)
    return (vertices_np[remap], out_faces.astype(np.uint32), normals.astype(np.float32), remap)


def _compute_vertex_tangents(verts, faces, uvs, normals):
    """Per-vertex tangents (Lengyel) orthonormalized against `normals`. Returns [N,4]:
    unit tangent xyz + handedness w (the bitangent is w * cross(N, T)). Pure torch."""
    N = verts.shape[0]
    i0, i1, i2 = faces[:, 0].long(), faces[:, 1].long(), faces[:, 2].long()
    e1, e2 = verts[i1] - verts[i0], verts[i2] - verts[i0]
    d1, d2 = uvs[i1] - uvs[i0], uvs[i2] - uvs[i0]
    denom = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = 1.0 / torch.where(denom.abs() < 1e-20, torch.full_like(denom, 1e-20), denom)
    tan = (d2[:, 1:2] * e1 - d1[:, 1:2] * e2) * r[:, None]          # [F,3]
    bit = (d1[:, 0:1] * e2 - d2[:, 0:1] * e1) * r[:, None]
    tacc = torch.zeros((N, 3), device=verts.device, dtype=verts.dtype)
    bacc = torch.zeros((N, 3), device=verts.device, dtype=verts.dtype)
    for idx in (i0, i1, i2):
        tacc.scatter_add_(0, idx[:, None].expand(-1, 3), tan)
        bacc.scatter_add_(0, idx[:, None].expand(-1, 3), bit)
    n = torch.nn.functional.normalize(normals, dim=-1, eps=1e-6)
    # Gram-Schmidt: drop the normal component, then renormalize.
    t = torch.nn.functional.normalize(tacc - n * (n * tacc).sum(-1, keepdim=True), dim=-1, eps=1e-6)
    w = torch.sign((torch.cross(n, t, dim=-1) * bacc).sum(-1))
    w = torch.where(w == 0, torch.ones_like(w), w)                 # degenerate → right-handed
    return torch.cat([t, w[:, None]], dim=-1)


def _vertex_tangents_for_item(lv, lf, uv, low_n_attr_i, dev):
    """Per-item shading normals + tangents. Shared by the bake (BakeNormalMapFromMesh) and the
    export attach (ApplyTextureToMesh) so their basis can't diverge. `low_n_attr_i` is the
    mesh's per-item normals or None (then computed). Returns (low_n [N,3], tangents [N,4])."""
    low_n = low_n_attr_i.to(dev).float() if low_n_attr_i is not None else _compute_vertex_normals(lv, lf)
    tangents = _compute_vertex_tangents(lv, lf, uv.to(dev).float(), low_n)
    return low_n, tangents


def _barycentric(p, tri):
    """Barycentric coords [N,3] of points p [N,3] wrt triangles tri [N,3,3] (per-pair)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(-1)
    d01 = (v0 * v1).sum(-1)
    d11 = (v1 * v1).sum(-1)
    d20 = (v2 * v0).sum(-1)
    d21 = (v2 * v1).sum(-1)
    denom = d00 * d11 - d01 * d01
    denom = torch.where(denom.abs() < 1e-20, torch.full_like(denom, 1e-20), denom)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return torch.stack([1.0 - v - w, v, w], dim=-1)


def _bake_normal_map(high_v, high_f, high_n, low_v_np, low_f_np, low_uv_np, low_n, tangents,
                     resolution, cage_distance=0.05, ignore_backfaces=True):
    """Tangent-space normal map (glTF/OpenGL +Y) of the high-poly baked into the low-poly's UV
    layout. Per texel a cage ray (along the normal, over cage_distance * bbox-diagonal) finds the
    matching high-poly surface, whose normal is projected into the texel's TBN frame.
    ignore_backfaces skips surfaces facing away (crevices/enclosures); misses fall back to
    closest-point. Returns [H,W,3] in [0,1]."""
    dev = comfy.model_management.get_torch_device()
    H = W = int(resolution)
    flat = np.array([0.5, 0.5, 1.0], dtype=np.float32)

    # One rasterization, then interpolate position/normal/tangent/handedness by indexing it.
    face_idx, bary_uv, mask = _rasterize_uv_barycentric(low_f_np, low_uv_np, resolution)
    if not mask.any():
        return np.tile(flat, (H, W, 1))
    lf = torch.from_numpy(np.ascontiguousarray(low_f_np).astype(np.int64)).to(dev)
    lv = torch.from_numpy(np.ascontiguousarray(low_v_np, dtype=np.float32)).to(dev)
    low_n = low_n.to(dev).float()
    tangents = tangents.to(dev).float()
    m = mask
    fsel = face_idx[m]                                                  # [K] source face per texel
    bsel = bary_uv[m]                                                   # [K,3]
    vtri = lf[fsel]                                                     # [K,3] vertex ids

    def _interp(attr):                                                  # attr [N,C] -> [K,C]
        return (bsel[:, :, None] * attr[vtri]).sum(1)

    P = _interp(lv)                                                     # [K,3] world pos
    Nl = torch.nn.functional.normalize(_interp(low_n), dim=-1, eps=1e-6)
    Tl = _interp(tangents[:, :3])
    Wl = _interp(tangents[:, 3:4])[:, 0]

    hv = high_v.to(dev).float()
    hf = high_f.to(device=dev, dtype=torch.int32)
    tri = hv[hf]
    bvh = _build_triangle_bvh(tri)

    # Cage ray-cast: from cage outward, march back along -normal and take the nearest (outermost)
    # hit. Closest-point is the fallback where the ray misses.
    diag = float((hv.amax(0) - hv.amin(0)).norm().clamp_min(1e-6))
    cage = max(1e-6, float(cage_distance) * diag)
    origin = P + Nl * cage
    t_hit, f_hit, ray_hit = _closest_hit_rays_bvh(origin, -Nl, tri, bvh, tmin=0.0, tmax=2.0 * cage,
                                                  cull_backface=bool(ignore_backfaces))
    bface = f_hit.clamp_min(0)
    hitpoint = origin - t_hit[:, None] * Nl
    # Closest-point fallback only for texels the ray missed (usually few) — running it over every
    # texel wastes a full BVH traversal on the ones already resolved by the ray.
    miss = ~ray_hit
    if bool(miss.any()):
        bp_m, bf_m = _closest_points_on_mesh_bvh(P[miss], tri, bvh, return_face=True)
        bface = bface.clone()
        hitpoint = hitpoint.clone()
        bface[miss] = bf_m.clamp_min(0)
        hitpoint[miss] = bp_m

    htri = tri[bface]                                                  # [K,3,3]
    bary = _barycentric(hitpoint, htri)
    hn_tri = high_n.to(dev).float()[hf[bface]]                         # [K,3,3] vertex normals
    Nh = torch.nn.functional.normalize((bary[:, :, None] * hn_tri).sum(1), dim=-1, eps=1e-6)

    # Per-texel TBN (Gram-Schmidt tangent against the interpolated normal).
    T = torch.nn.functional.normalize(Tl - Nl * (Nl * Tl).sum(-1, keepdim=True), dim=-1, eps=1e-6)
    Bn = Wl[:, None] * torch.cross(Nl, T, dim=-1)
    nz = (Nh * Nl).sum(-1)                                             # reused as z-channel and the back-face test
    ts = torch.stack([(Nh * T).sum(-1), (Nh * Bn).sum(-1), nz], dim=-1)
    ts = torch.nn.functional.normalize(ts, dim=-1, eps=1e-6)
    # Safety net: if the matched high normal faces away from the texel (a back surface the fallback
    # grabbed in a deep crevice), use the flat base normal rather than a wrong one.
    ts[nz < 0.0] = torch.tensor([0.0, 0.0, 1.0], device=dev)
    enc = ts.mul_(0.5).add_(0.5).clamp_(0.0, 1.0)                      # encode in place (ts is dead)

    out = torch.from_numpy(np.tile(flat, (H, W, 1))).to(dev)
    out[m] = enc
    # Dilate into the UV gutter so bilinear/mip sampling at chart edges doesn't bleed flat blue.
    return _jfa_fill_gpu(out.cpu().numpy(), mask.cpu().numpy())


def _jfa_fill_gpu(img01, mask):
    """Fill uncovered texels with nearest covered value via GPU Jump Flooding
    (O(log n) passes; replaces cv2.inpaint). img01 [H,W,C] float, mask [H,W] bool."""
    dev = comfy.model_management.get_torch_device()
    return _jfa_fill(torch.from_numpy(np.ascontiguousarray(img01)).to(dev).float(),
                     torch.from_numpy(np.ascontiguousarray(mask)).to(dev)).cpu().numpy()


def _jfa_fill(it, mm):
    """`_jfa_fill_gpu` on device tensors, returning one."""
    if not bool(mm.any()):
        return it
    dev = it.device
    H, W = mm.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.int32, device=dev),
        torch.arange(W, dtype=torch.int32, device=dev),
        indexing="ij",
    )
    by = torch.where(mm, yy, torch.full_like(yy, -1))
    bx = torch.where(mm, xx, torch.full_like(xx, -1))
    step = 1 << ((max(H, W) - 1).bit_length() - 1)
    while step >= 1:
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy == 0 and dx == 0:
                    continue
                ny = (yy + dy).clamp(0, H - 1)
                nx = (xx + dx).clamp(0, W - 1)
                cby = by[ny, nx]
                cbx = bx[ny, nx]
                valid = cby >= 0
                dc = torch.where(valid, (yy - cby) ** 2 + (xx - cbx) ** 2, 1 << 30)
                db = torch.where(by >= 0, (yy - by) ** 2 + (xx - bx) ** 2, 1 << 30)
                take = valid & (dc < db)
                by = torch.where(take, cby, by)
                bx = torch.where(take, cbx, bx)
        step //= 2
    flat_idx = by.clamp_min_(0).long().mul_(W).add_(bx.clamp_min_(0))
    return it.reshape(-1, it.shape[-1])[flat_idx.reshape(-1)].reshape(H, W, -1)


def _seam_fill(img01, mask):
    """Fill UV-gutter texels (so seams don't pull in black) via JFA nearest-coverage."""
    return _jfa_fill_gpu(img01, mask)


def _normalize_uvs_to_unit(uv_np, normalize=True, log_prefix=None):
    """Uniformly fit a UV bbox into [0,1] when it spills outside (preserves aspect;
    no-op if already in [0,1]; not a UDIM de-tiler). Shared deterministic helper —
    bake and ApplyTextureToMesh both call it so UVs agree (keep both paths in sync).
    Returns float32 [N,2]."""
    uv_np = uv_np.astype(np.float32)
    uv_min = uv_np.min(axis=0)
    uv_max = uv_np.max(axis=0)
    out_of_unit = (uv_min.min() < -1e-4) or (uv_max.max() > 1.0001)
    if not (normalize and out_of_unit):
        return uv_np
    extent = float((uv_max - uv_min).max())
    span = max(float(uv_max[0] - uv_min[0]), float(uv_max[1] - uv_min[1]))
    if span > 1.5 and log_prefix:
        logging.warning(
            f"{log_prefix} UV span {span:.2f} looks like a tiled/UDIM layout; "
            f"uniform-fitting it into [0,1] will overlap tiles. Re-unwrap upstream instead.")
    if extent > 0:
        uv_np = ((uv_np - uv_min) / extent).astype(np.float32)
        if log_prefix:
            logging.info(f"{log_prefix} normalized UVs into [0,1] (uniform scale 1/{extent:.4f})")
    return uv_np


def bake_texture_from_voxel_fn(vertices, faces, voxel_coords, voxel_colors,
                               resolution, texture_size, uvs,
                               normalize_uvs=True, reference=None, pbar=None):
    """Bake a baseColor (+ optional metallicRoughness) texture: rasterize in UV space,
    sample each texel from the sparse voxel volume. `uvs` (N,2) is the existing layout,
    1:1 with `vertices` (never unwraps). Returns (v, f, uvs, texture, mr). Ticks `pbar`
    once per stage; size it 5 per bake."""
    # _tick fires once per stage boundary, including no-op stages, so the 5-tick pbar stays aligned.
    _tq = tqdm(total=5, desc="Bake texture", leave=False)

    def _tick(name):
        _tq.set_postfix_str(name)
        _tq.update(1)
        if pbar is not None:
            pbar.update(1)

    v_np = vertices.detach().cpu().numpy().astype(np.float32)
    f_np = faces.detach().cpu().numpy().astype(np.uint32)

    uv_np = uvs.detach().cpu().numpy().astype(np.float32)
    if uv_np.shape[0] != v_np.shape[0]:
        raise ValueError(
            f"BakeTextureFromVoxel: UVs ({uv_np.shape[0]}) must be 1:1 "
            f"with vertices ({v_np.shape[0]})."
        )
    uv_np = _normalize_uvs_to_unit(uv_np, normalize_uvs, log_prefix="[BakeTextureFromVoxel]  ")
    new_verts, new_faces, new_uvs = v_np, f_np, uv_np

    _tick("uvs")

    position_map, mask = _bake_position_map(new_verts, new_faces, new_uvs, texture_size)
    _tick("rasterize")

    if reference is not None:
        # Back-project onto the dense surface before sampling (smooth bake on coarse
        # meshes, not along flat triangle chords).
        position_map = _back_project_positions(position_map, mask, reference[0], reference[1])
    _tick("back-project")

    attrs = _sample_voxel_attrs_per_texel(
        position_map, mask, voxel_coords, voxel_colors, resolution,
    )
    _tick("sample")

    # PBR layout (upstream pbr_attr_layout): 0:3 base_color, 3 metallic, 4 roughness, 5 alpha.
    C = attrs.shape[-1]
    base_color = np.ascontiguousarray(attrs[..., 0:3])
    has_pbr = C >= 5
    # alpha (idx 5) ignored — meshes kept opaque (upstream OPAQUE alpha_mode).

    mr_image = None
    if has_pbr:
        # glTF metallicRoughness: R unused, G=roughness, B=metallic.
        mr = np.empty((*attrs.shape[:-1], 3), dtype=attrs.dtype)
        mr[..., 0] = 0.0
        mr[..., 1] = attrs[..., 4]
        mr[..., 2] = attrs[..., 3]
    del attrs

    base_color = _seam_fill(base_color, mask)
    if has_pbr:
        mr_image = _seam_fill(mr, mask)

    device = vertices.device
    out_v = torch.from_numpy(new_verts).to(device=device, dtype=torch.float32)
    out_f = torch.from_numpy(new_faces.astype(np.int32)).to(device=device, dtype=torch.int32)
    out_uvs = torch.from_numpy(new_uvs).to(device=device, dtype=torch.float32)
    out_tex = torch.from_numpy(np.ascontiguousarray(base_color)).to(device=device, dtype=torch.float32)
    out_mr = (torch.from_numpy(np.ascontiguousarray(mr_image)).to(device=device, dtype=torch.float32)
              if mr_image is not None else None)
    _tick("finalize")
    _tq.close()
    return out_v, out_f, out_uvs, out_tex, out_mr


def _mr_channel(packed_mr, ch, ref):
    """Pull one channel (G=roughness idx 1, B=metallic idx 2) from a packed glTF MR map
    as 3-channel grayscale [H,W,3] in [0,1]. Black sized like `ref` if no MR map."""
    if packed_mr is None:
        return torch.zeros((*ref.shape[:-1], 1), dtype=torch.float32).expand(-1, -1, 3)
    m = packed_mr[..., ch:ch + 1].float().clamp(0.0, 1.0).cpu()
    return m.expand(-1, -1, 3)


class BakeTextureFromVoxel(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BakeTextureFromVoxel",
            display_name="Bake Texture From Voxel",
            category="3d/texturing",
            description=(
                "Bakes PBR textures onto the mesh's existing UV layout (trilinear-sample the "
                "sparse voxel volume). Does NOT unwrap — connect a UV unwrap node upstream. Outputs "
                "base_color + metallic/roughness grayscale IMAGEs (black if no PBR); feed them to "
                "ApplyTextureToMesh (SAME mesh) for SaveGLB."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Voxel.Input("voxel_colors"),
                IO.Int.Input("texture_size", display_name="resolution", default=2048, min=64, max=8192,
                             tooltip="Square UV atlas resolution."),
                IO.Mesh.Input("reference_mesh", optional=True,
                              tooltip=(
                                  "Optional dense pre-decimation mesh; back-projects each texel onto its "
                                  "true surface before sampling, removing faceted baking on coarse meshes.")),
            ],
            outputs=[
                IO.Image.Output(display_name="base_color"),
                IO.Image.Output(display_name="metallic"),
                IO.Image.Output(display_name="roughness"),
            ],
        )

    @classmethod
    def execute(cls, mesh, voxel_colors, texture_size, reference_mesh=None):
        reference_faces = _mesh_face_count(reference_mesh if reference_mesh is not None else mesh)
        memory_required = max(texture_size * texture_size * 512, reference_faces * 512)
        _prepare_gpu_mesh_processing(comfy.model_management.get_torch_device(), memory_required)
        voxels = voxel_colors
        coords = voxels.data
        colors = voxels.voxel_colors
        resolution = voxels.resolution
        mesh_uvs = mesh.uvs
        if mesh_uvs is None:
            raise ValueError(
                "BakeTextureFromVoxel: input mesh has no UVs. This node bakes onto the "
                "mesh's existing UV layout and never unwraps — connect a UV unwrap node "
                "(e.g. Trellis2OfficialUnwrap or TorchXatlasUVWrap) before it.")

        if coords.shape[-1] == 4:
            # Sparse coords have a batch column; bake per-item.
            batch_idx = coords[:, 0].long()
            voxel_xyz = coords[:, 1:]
            mesh_batch_size = int(mesh.vertices.shape[0])
            out_tex, out_mr = [], []
            # 5 ticks per item; skipped items tick all 5 to stay aligned.
            pbar = comfy.utils.ProgressBar(mesh_batch_size * 5)
            for i in range(mesh_batch_size):
                sel = batch_idx == i
                item_coords = voxel_xyz[sel]
                item_colors = colors[sel]
                v_i, f_i, *_ = get_mesh_batch_item(mesh, i)
                if item_coords.shape[0] == 0 or f_i.numel() == 0:
                    logging.warning(f"BakeTextureFromVoxel: skipping batch {i} (empty voxel/mesh)")
                    pbar.update(5)
                    out_tex.append(torch.zeros((texture_size, texture_size, 3)))
                    out_mr.append(None)
                    continue
                ev_i = mesh_uvs[i, :v_i.shape[0]]
                ref_i = None
                if reference_mesh is not None:
                    ref_index = i if reference_mesh.vertices.shape[0] > 1 else 0
                    rv_i, rf_i, *_ = get_mesh_batch_item(reference_mesh, ref_index)
                    ref_i = (rv_i, rf_i)
                _bv, _bf, _bu, bt, bmr = bake_texture_from_voxel_fn(
                    v_i, f_i, item_coords, item_colors,
                    resolution=resolution, texture_size=texture_size,
                    uvs=ev_i,
                    reference=ref_i, pbar=pbar,
                )
                out_tex.append(bt)
                out_mr.append(bmr)
            if not out_tex:
                # All items skipped — emit one black map so IMAGE outputs stay valid.
                black = torch.zeros((1, texture_size, texture_size, 3))
                return IO.NodeOutput(black, black, black)
            # Stack [B,H,W,3]; split packed MR (G=roughness, B=metallic) into grayscale maps.
            base_maps = [t.float().clamp(0.0, 1.0).cpu() for t in out_tex]
            metallic_maps = [_mr_channel(m, 2, out_tex[0]) for m in out_mr]
            roughness_maps = [_mr_channel(m, 1, out_tex[0]) for m in out_mr]
            if len(base_maps) == 1:
                base_img = base_maps[0].unsqueeze(0)
                metallic_img = metallic_maps[0].unsqueeze(0)
                roughness_img = roughness_maps[0].unsqueeze(0)
            else:
                base_img = torch.stack(base_maps, dim=0)
                metallic_img = torch.stack(metallic_maps, dim=0)
                roughness_img = torch.stack(roughness_maps, dim=0)
            return IO.NodeOutput(base_img, metallic_img, roughness_img)

        # Single-item path.
        v0 = mesh.vertices.squeeze(0)
        f0 = mesh.faces.squeeze(0)
        ev0 = mesh_uvs.squeeze(0)
        ref0 = None
        if reference_mesh is not None:
            ref0 = (reference_mesh.vertices.squeeze(0), reference_mesh.faces.squeeze(0))
        pbar = comfy.utils.ProgressBar(5)  # 5 stage ticks
        _bv, _bf, _bu, bt, bmr = bake_texture_from_voxel_fn(
            v0, f0, coords, colors,
            resolution=resolution, texture_size=texture_size,
            uvs=ev0,
            reference=ref0, pbar=pbar,
        )
        base_img = bt.float().clamp(0.0, 1.0).cpu().unsqueeze(0)
        metallic_img = _mr_channel(bmr, 2, bt).unsqueeze(0)
        roughness_img = _mr_channel(bmr, 1, bt).unsqueeze(0)
        return IO.NodeOutput(base_img, metallic_img, roughness_img)


class MeshTextureToImage(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MeshTextureToImage",
            display_name="Mesh Texture to Image",
            category="3d/texturing",
            description=(
                "Extracts a mesh's baked textures as individual IMAGEs: base_color, metallic, "
                "roughness, occlusion and normal_map. Channels with nothing baked come back "
                "neutral (occlusion white, normal flat)."
            ),
            inputs=[IO.Mesh.Input("mesh")],
            outputs=[
                IO.Image.Output(display_name="base_color"),
                IO.Image.Output(display_name="metallic"),
                IO.Image.Output(display_name="roughness"),
                IO.Image.Output(display_name="occlusion"),
                IO.Image.Output(display_name="normal_map"),
            ],
        )

    @classmethod
    def execute(cls, mesh):
        def _as_image(tex):
            # Mesh textures are (B,H,W,3) float [0,1] — already IMAGE layout.
            if tex is None:
                return None
            t = tex.float().clamp(0.0, 1.0).cpu()
            if t.ndim == 3:
                t = t.unsqueeze(0)
            return t

        base = _as_image(mesh.texture)
        mr = _as_image(mesh.metallic_roughness)
        normal_map = _as_image(mesh.normal_map)

        if base is None:
            raise ValueError(
                "MeshTextureToImage: mesh has no baseColor texture. Run "
                "BakeTextureFromVoxel first (PaintMesh only sets vertex colors, not a texture)."
            )
        if mr is None:
            mr = torch.zeros_like(base)
        if normal_map is None:
            normal_map = torch.ones_like(base) * torch.tensor([0.5, 0.5, 1.0])   # neutral flat normal
        # Unpack the ORM map (R=occlusion, G=roughness, B=metallic) to 3-channel grayscale.
        metallic = mr[..., 2:3].expand(-1, -1, -1, 3).contiguous()
        roughness = mr[..., 1:2].expand(-1, -1, -1, 3).contiguous()
        # R is real occlusion only if AO was baked; else it's the unused zero channel, which as
        # "occlusion" would read fully-dark — so report white unless occlusion_in_mr is set.
        if mesh.occlusion_in_mr:
            occlusion = mr[..., 0:1].expand(-1, -1, -1, 3).contiguous()
        else:
            occlusion = torch.ones_like(base)
        return IO.NodeOutput(base, metallic, roughness, occlusion, normal_map)


class ApplyTextureToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="ApplyTextureToMesh",
            display_name="Apply Texture to Mesh",
            category="3d/texturing",
            description=(
                "Attaches baked texture IMAGEs to a mesh's UV layout for SaveGLB. Feed the SAME mesh you baked"
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Image.Input("base_color"),
                IO.Image.Input("metallic", optional=True),
                IO.Image.Input("roughness", optional=True),
                IO.Image.Input("occlusion", optional=True),
                IO.Image.Input("normal_map", optional=True),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, mesh, base_color, metallic=None, roughness=None, occlusion=None, normal_map=None):
        mesh_uvs = mesh.uvs
        if mesh_uvs is None:
            raise ValueError(
                "ApplyTextureToMesh: mesh has no UVs. Connect the same UV-unwrapped mesh "
                "you fed to BakeTextureFromVoxel.")

        # Re-derive the exact UVs the bake used (shared _normalize_uvs_to_unit), per item.
        if mesh_uvs.ndim == 3:
            new_uvs = mesh_uvs.clone()
            for i in range(mesh_uvs.shape[0]):
                v_i, _f_i, *_ = get_mesh_batch_item(mesh, i)
                n = v_i.shape[0]
                norm = _normalize_uvs_to_unit(mesh_uvs[i, :n].detach().cpu().numpy())
                new_uvs[i, :n] = torch.from_numpy(norm).to(new_uvs)
        else:
            norm = _normalize_uvs_to_unit(mesh_uvs.detach().cpu().numpy())
            new_uvs = torch.from_numpy(norm).to(mesh_uvs)

        out_mesh = copy.copy(mesh)
        out_mesh.uvs = new_uvs
        out_mesh.texture = base_color.float().clamp(0.0, 1.0).cpu()
        out_mesh.face_material_ids = None
        out_mesh.material_slots = None
        if normal_map is not None:
            # Recompute tangents (shared helper, same normalized UVs → same basis as the bake)
            # and export the smooth normals the TBN was built on — without a NORMAL attribute the
            # viewer shades flat and the tangent-space detail fights the faceting.
            dev = comfy.model_management.get_torch_device()
            low_n_attr = mesh.normals
            B = int(mesh.vertices.shape[0])
            Nmax = int(mesh.vertices.shape[1]) if mesh.vertices.ndim == 3 else int(mesh.vertices.shape[0])
            tangents_padded = torch.zeros((B, Nmax, 4), dtype=torch.float32)
            normals_padded = torch.zeros((B, Nmax, 3), dtype=torch.float32)
            for i in range(B):
                v_i, f_i, *_ = get_mesh_batch_item(mesh, i)
                n = int(v_i.shape[0])
                if f_i.numel() == 0:
                    continue
                lv, lf = v_i.to(dev).float(), f_i.to(dev).long()
                uv_i = new_uvs[i, :n] if new_uvs.ndim == 3 else new_uvs[:n]
                n_attr_i = low_n_attr[i, :n] if low_n_attr is not None else None
                low_n, tangents = _vertex_tangents_for_item(lv, lf, uv_i, n_attr_i, dev)
                tangents_padded[i, :n] = tangents.cpu()
                normals_padded[i, :n] = low_n.cpu()
            out_mesh.normal_map = normal_map.float().clamp(0.0, 1.0).cpu()
            out_mesh.tangents = tangents_padded
            out_mesh.normals = normals_padded
        if metallic is not None or roughness is not None or occlusion is not None:
            # Pack glTF ORM (R=occlusion, G=roughness, B=metallic); missing → 1/1/0. Maps may
            # arrive at different resolutions, so resize each channel to a common H×W first.
            provided = [x for x in (metallic, roughness, occlusion) if x is not None]
            B = int(provided[0].shape[0])
            H = max(int(x.shape[1]) for x in provided)
            W = max(int(x.shape[2]) for x in provided)

            def _chan(img, default):
                if img is None:
                    return torch.full((B, H, W, 1), float(default))
                t = img[..., 0:1].float().clamp(0.0, 1.0).cpu()
                if int(t.shape[1]) != H or int(t.shape[2]) != W:
                    t = torch.nn.functional.interpolate(t.permute(0, 3, 1, 2), size=(H, W),
                                                        mode="bilinear", align_corners=False).permute(0, 2, 3, 1)
                return t

            out_mesh.metallic_roughness = torch.cat(
                [_chan(occlusion, 1.0), _chan(roughness, 1.0), _chan(metallic, 0.0)], dim=-1)
            if occlusion is not None:
                # Tells SaveGLB to also point occlusionTexture at the MR image (R = AO).
                out_mesh.occlusion_in_mr = True
        return IO.NodeOutput(out_mesh)


class BakeNormalMapFromMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BakeNormalMapFromMesh",
            display_name="Bake Normal Map from Mesh",
            category="3d/texturing",
            description=(
                "Bakes a tangent-space normal map (glTF/OpenGL +Y) from a high-poly mesh into a "
                "low-poly's UV layout, capturing detail lost during decimation. Feed the UV-unwrapped "
                "low_poly and the high_poly it was decimated from. Outputs an image for "
                "Apply Texture To Mesh's normal_map input."
            ),
            inputs=[
                IO.Mesh.Input("low_poly"),
                IO.Mesh.Input("high_poly"),
                IO.Int.Input("resolution", default=1024, min=64, max=8192, step=64,
                             display_name="resolution"),
                IO.Float.Input("cage_distance", default=0.05, min=0.001, max=0.5, step=0.001,
                               tooltip="Surface search band, as a fraction of the bounding box diagonal. "
                                       "Raise for wrong/missing patches under heavy decimation; "
                                       "lower if it grabs across gaps."),
                IO.Boolean.Input("ignore_backfaces", default=True,
                                 tooltip="Skip high-poly surfaces facing away from the texel, so "
                                         "crevices/enclosed spaces don't grab the opposite wall. "
                                         "Disable only if the high-poly winding is inconsistent."),
            ],
            outputs=[IO.Image.Output(display_name="normal_map")],
        )

    @classmethod
    def execute(cls, low_poly, high_poly, resolution, cage_distance=0.05, ignore_backfaces=True):
        low_uvs = low_poly.uvs
        if low_uvs is None:
            raise ValueError(
                "BakeNormalMapFromMesh: low_poly has no UVs. Connect the UV-unwrapped "
                "low-poly (the same one you fed to BakeTextureFromVoxel); this node bakes "
                "onto existing UVs and never unwraps.")
        dev = comfy.model_management.get_torch_device()

        low_n_attr = low_poly.normals
        high_n_attr = high_poly.normals
        B = int(low_poly.vertices.shape[0])
        h_batch = int(high_poly.vertices.shape[0])

        imgs = []
        for i in range(B):
            v_i, f_i, *_ = get_mesh_batch_item(low_poly, i)
            n = int(v_i.shape[0])
            if f_i.numel() == 0:
                logging.warning(f"BakeNormalMapFromMesh: skipping batch {i} (empty mesh)")
                imgs.append(torch.full((int(resolution), int(resolution), 3), 0.5))
                continue

            uv_i = low_uvs[i, :n] if low_uvs.ndim == 3 else low_uvs[:n]
            uv_np = _normalize_uvs_to_unit(uv_i.detach().cpu().numpy(), log_prefix="[BakeNormalMapFromMesh]  ")

            lv = v_i.to(dev).float()
            lf = f_i.to(dev).long()
            # Tangents build the per-texel TBN; ApplyTextureToMesh recomputes the same basis on export.
            n_attr_i = low_n_attr[i, :n] if low_n_attr is not None else None
            low_n, tangents = _vertex_tangents_for_item(lv, lf, torch.from_numpy(uv_np).to(dev), n_attr_i, dev)

            hv_i, hf_i, *_ = get_mesh_batch_item(high_poly, i if h_batch > 1 else 0)
            hv = hv_i.to(dev).float()
            hf = hf_i.to(dev).long()
            high_n = (high_n_attr[i, :hv.shape[0]].to(dev).float() if high_n_attr is not None
                      else _compute_vertex_normals(hv, hf))

            img = _bake_normal_map(
                hv, hf, high_n,
                lv.detach().cpu().numpy(), lf.detach().cpu().numpy().astype(np.uint32), uv_np,
                low_n, tangents, resolution, cage_distance=float(cage_distance),
                ignore_backfaces=bool(ignore_backfaces),
            )
            imgs.append(torch.from_numpy(np.ascontiguousarray(img)).float())

        normal_img = torch.stack([t.clamp(0.0, 1.0) for t in imgs], dim=0)
        return IO.NodeOutput(normal_img)


class BakeAmbientOcclusion(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BakeAmbientOcclusion",
            display_name="Bake Ambient Occlusion",
            category="3d/texturing",
            description=(
                "Bakes an ambient-occlusion map from a high-poly mesh into a low-poly's UV "
                "layout (white = open, dark = crevices). Feed the UV-unwrapped low_poly and the "
                "high_poly it was decimated from. Outputs a grayscale image for "
                "Apply Texture To Mesh's occlusion input (packed into the ORM map / occlusionTexture)."
            ),
            inputs=[
                IO.Mesh.Input("low_poly"),
                IO.Mesh.Input("high_poly"),
                IO.Int.Input("resolution", default=1024, min=64, max=8192, step=64),
                IO.Int.Input("samples", default=64, min=4, max=1024, step=4,
                             tooltip="Rays per texel. More = smoother, slower. Raise if grainy."),
                IO.Float.Input("max_distance", default=0.5, min=0.01, max=2.0, step=0.01,
                               tooltip="Ray length, as a fraction of the bounding box diagonal. "
                                       "Smaller = tighter, more local occlusion."),
                IO.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05,
                               tooltip="Scales the occlusion. >1 darkens, <1 lightens."),
                IO.Float.Input("bias", default=0.01, min=0.0001, max=0.2, step=0.0005,
                               tooltip="Ray origin lift off the surface, as a fraction of the bounding box "
                                       "diagonal. Raise if even surfaces show dark blotches/holes."),
            ],
            outputs=[IO.Image.Output(display_name="occlusion")],
        )

    @classmethod
    def execute(cls, low_poly, high_poly, resolution, samples, max_distance, strength, bias):
        low_uvs = low_poly.uvs
        if low_uvs is None:
            raise ValueError(
                "BakeAmbientOcclusion: low_poly has no UVs. Connect the UV-unwrapped low-poly "
                "(the same one used for the other bakes); this node never unwraps.")
        dev = comfy.model_management.get_torch_device()
        low_n_attr = low_poly.normals
        B = int(low_poly.vertices.shape[0])
        h_batch = int(high_poly.vertices.shape[0])

        # Absolute 0-1000 bar; each batch item owns a slice, filled as its ray chunks complete.
        pbar = comfy.utils.ProgressBar(1000)
        imgs = []
        for i in range(B):
            lo, hi = (1000 * i) // B, (1000 * (i + 1)) // B
            v_i, f_i, *_ = get_mesh_batch_item(low_poly, i)
            n = int(v_i.shape[0])
            if f_i.numel() == 0:
                logging.warning(f"BakeAmbientOcclusion: skipping batch {i} (empty mesh)")
                imgs.append(torch.ones((int(resolution), int(resolution), 3)))
                pbar.update_absolute(hi, 1000)
                continue

            uv_i = low_uvs[i, :n] if low_uvs.ndim == 3 else low_uvs[:n]
            uv_np = _normalize_uvs_to_unit(uv_i.detach().cpu().numpy(), log_prefix="[BakeAmbientOcclusion]  ")
            lv = v_i.to(dev).float()
            lf = f_i.to(dev).long()
            low_n = (low_n_attr[i, :n].to(dev).float() if low_n_attr is not None
                     else _compute_vertex_normals(lv, lf))

            hv_i, hf_i, *_ = get_mesh_batch_item(high_poly, i if h_batch > 1 else 0)
            img = _bake_ambient_occlusion(
                hv_i.to(dev).float(), hf_i.to(dev).long(),
                lv.detach().cpu().numpy(), lf.detach().cpu().numpy().astype(np.uint32), uv_np,
                low_n, resolution, num_samples=int(samples),
                max_distance=float(max_distance), strength=float(strength), bias=float(bias),
                pbar=pbar, pbar_range=(lo, hi),
            )
            imgs.append(torch.from_numpy(np.ascontiguousarray(img)).float())
            pbar.update_absolute(hi, 1000)

        ao_img = torch.stack([t.clamp(0.0, 1.0) for t in imgs], dim=0)
        return IO.NodeOutput(ao_img)


def _xyz_dict(v):
    return {"x": float(v[0]), "y": float(v[1]), "z": float(v[2])}


def _mesh_view_cameras(camera_info, lv):
    """Cameras RenderMesh renders and BakeTextureFromViews projects from: every camera of camera_info (one, or a
    list from Create Camera Orbit) with the target defaulting to the mesh centre, else an auto-framed front view."""
    center = (lv.amax(0) + lv.amin(0)) * 0.5
    if camera_info is None:
        radius = float((lv - center).norm(dim=-1).amax().clamp_min(1e-6))
        dist = radius / math.tan(math.radians(20.0)) * 1.04
        return [{"position": _xyz_dict(center + center.new_tensor([0.0, 0.0, dist])), "target": _xyz_dict(center),
                 "fov": 40.0, "zoom": 1.0, "cameraType": "perspective"}]
    return [{**cam, "target": cam.get("target") or _xyz_dict(center)} for cam in camera_list(camera_info)]


def _mesh_view_camera(camera_info, dev):
    """(eye, f, r, u, fov_rad, ortho_half) of a camera_info with a target: look-at towards its three.js "up"
    (default +Y), fov narrowed by zoom; ortho_half is half the visible height of orthographic cameras."""
    eye, target = torch.tensor(_xyz(camera_info.get("position", {})), device=dev), torch.tensor(_xyz(camera_info["target"]), device=dev)
    f, r, u = _camera_basis(eye, target, torch.tensor(_xyz(camera_info.get("up", {"y": 1.0})), device=dev))
    zoom = max(float(camera_info.get("zoom", 1.0) or 1.0), 1e-3)  # three.js digital zoom scales focal length
    half_tan = math.tan(math.radians(float(camera_info.get("fov", 0) or 0) or 40.0) * 0.5) / zoom
    ortho_half = None
    if str(camera_info.get("cameraType", "")).lower().startswith("ortho"):
        # Viewer cameras carry their frustum; others frame like a perspective camera at the target distance.
        frustum = camera_info.get("frustum")
        ortho_half = ((float(frustum["top"]) - float(frustum["bottom"])) * 0.5 / zoom if frustum
                      else float((target - eye).norm()) * half_tan)
    return eye, f, r, u, 2.0 * math.atan(half_tan), ortho_half


RENDER_MESH_SHADOW_SAMPLES = 16
RENDER_MESH_CLAY_SRGB = 0.72


GLTF_CLAMP_TO_EDGE = 33071
GLTF_MIRRORED_REPEAT = 33648


def _wrap_uv(uv, wrap):
    """uv addressed per axis by glTF sampler wrap modes (wrapS, wrapT): REPEAT, CLAMP_TO_EDGE, MIRRORED_REPEAT."""
    axes = []
    for axis, mode in enumerate(wrap):
        c = uv[:, axis]
        if mode == GLTF_CLAMP_TO_EDGE:
            c = c.clamp(0.0, 1.0)
        elif mode == GLTF_MIRRORED_REPEAT:
            c = 1.0 - (torch.remainder(c, 2.0) - 1.0).abs()
        else:
            c = c - torch.floor(c)
        axes.append(c)
    return torch.stack(axes, dim=-1)


def _factor_times_texture(factor, texture, uv, count, dev, wrap=None, sampler=None, uv_grad=None,
                          texture_filter=None):
    """Linear factor times an sRGB texture sampled at uv, addressed by the sampler `wrap` modes when given,
    [count, 3]."""
    color = torch.as_tensor(factor, dtype=torch.float32, device=dev)[:3].expand(count, 3)
    if texture is not None and uv is not None:
        color = color * _sample_texture(texture, uv, dev, wrap, sampler, uv_grad, texture_filter, srgb=True)
    return color


GLTF_REPEAT = (10497, 10497)
GLTF_MIPMAPPED = (GLTF_LINEAR_MIPMAP_LINEAR, GLTF_LINEAR)
VIEWER_CLAY_METALNESS, VIEWER_CLAY_ROUGHNESS = 0.0, 0.9


def _metalness_roughness(metallic_factor, roughness_factor, texture, uv, count, dev, wrap, sampler=None,
                         uv_grad=None, texture_filter=None):
    """Metalness and roughness per hit: the factors times the metallicRoughness texture's B and G channels, as
    three.js metalnessmap_fragment / roughnessmap_fragment."""
    metalness = torch.full((count,), float(metallic_factor), device=dev)
    roughness = torch.full((count,), float(roughness_factor), device=dev)
    if texture is not None and uv is not None:
        texel = _sample_texture(texture, uv, dev, wrap, sampler, uv_grad, texture_filter)
        metalness = metalness * texel[:, 2]
        roughness = roughness * texel[:, 1]
    return metalness, roughness


def _tangent_space_normal(texture, scale, uv, count, dev, wrap, sampler=None, uv_grad=None, texture_filter=None):
    """The normal map's tangent-space normal texel * 2 - 1 with xy times the normal scale, as three.js
    normal_fragment_maps; +Z, which leaves the surface normal unchanged, without a map."""
    if texture is None or uv is None:
        return torch.tensor([0.0, 0.0, 1.0], device=dev).expand(count, 3)
    texel = _sample_texture(texture, uv, dev, wrap, sampler, uv_grad, texture_filter) * 2.0 - 1.0
    return torch.cat([texel[:, :2] * float(scale), texel[:, 2:]], dim=-1)


def _occlusion(texture, strength, uv, count, dev, wrap, sampler=None, uv_grad=None, texture_filter=None):
    """three.js aomap_fragment's ambient occlusion factor (R - 1) x strength + 1; 1 without a map."""
    if texture is None or uv is None:
        return torch.ones(count, device=dev)
    return (_sample_texture(texture, uv, dev, wrap, sampler, uv_grad, texture_filter)[:, 0] - 1.0) * float(strength) + 1.0


def _auto_pbr_factor(material, key, auto):
    """A SetMeshMaterial / glTF factor, or Save GLB's automatic value when it is missing or negative."""
    value = (material or {}).get(key)
    return float(value) if value is not None and float(value) >= 0.0 else auto


def _material_slot_surface(slots, slot_ids, uv, dev, sampler=None, uv_grad=None):
    """Per hit, from each hit face's material slot: linear base colour, unlit flag, emitted radiance (emissive
    factor x emissive strength x emissive texture, as three.js totalEmissiveRadiance), metalness, roughness,
    tangent-space normal and ambient occlusion."""
    count = slot_ids.shape[0]
    albedo = torch.ones((count, 3), device=dev)
    emission = torch.zeros((count, 3), device=dev)
    unlit = torch.zeros(count, dtype=torch.bool, device=dev)
    metalness = torch.ones(count, device=dev)
    roughness = torch.ones(count, device=dev)
    normal = torch.tensor([0.0, 0.0, 1.0], device=dev).repeat(count, 1)
    occlusion = torch.ones(count, device=dev)
    for index, slot in enumerate(slots):
        sel = slot_ids == index
        if not bool(sel.any()):
            continue
        hits = int(sel.sum())
        slot_uv = uv[sel] if uv is not None else None
        sampling = {"sampler": sampler, "uv_grad": [g[sel] for g in uv_grad] if uv_grad is not None else None}
        albedo[sel] = _factor_times_texture(slot["factor"], slot["texture"], slot_uv, hits, dev,
                                            slot.get("wrap", GLTF_REPEAT), **sampling,
                                            texture_filter=slot.get("filter", GLTF_MIPMAPPED))
        emissive_factor = torch.as_tensor(slot.get("emissive_factor", (0.0, 0.0, 0.0)), dtype=torch.float32)
        if bool(emissive_factor.any()):
            emission[sel] = _factor_times_texture(emissive_factor * float(slot.get("emissive_strength", 1.0)),
                                                  slot.get("emissive"), slot_uv, hits, dev,
                                                  slot.get("emissive_wrap", GLTF_REPEAT), **sampling,
                                                  texture_filter=slot.get("emissive_filter", GLTF_MIPMAPPED))
        unlit[sel] = bool(slot["unlit"])
        metalness[sel], roughness[sel] = _metalness_roughness(
            slot.get("metallic_factor", 1.0), slot.get("roughness_factor", 1.0), slot.get("metallic_roughness"),
            slot_uv, hits, dev, slot.get("metallic_roughness_wrap", GLTF_REPEAT), **sampling,
            texture_filter=slot.get("metallic_roughness_filter", GLTF_MIPMAPPED))
        normal[sel] = _tangent_space_normal(slot.get("normal_map"), slot.get("normal_scale", 1.0), slot_uv, hits,
                                            dev, slot.get("normal_wrap", GLTF_REPEAT), **sampling,
                                            texture_filter=slot.get("normal_filter", GLTF_MIPMAPPED))
        occlusion[sel] = _occlusion(slot.get("occlusion"), slot.get("occlusion_strength", 1.0), slot_uv, hits, dev,
                                    slot.get("occlusion_wrap", GLTF_REPEAT), **sampling,
                                    texture_filter=slot.get("occlusion_filter", GLTF_MIPMAPPED))
    return albedo, unlit, emission, metalness, roughness, normal, occlusion


def _derivative_tangent_frame(lv, lf, uv, fh, N):
    """three.js getTangentFrame (normalmap_pars_fragment) per hit face, from the face's edges and UV deltas in
    place of screen derivatives: T and B are the surface gradients of u and v around N, scaled together so the
    longer is unit length; B is negated because GLTFLoader flips normalScale.y for derivative tangents."""
    corners = lv[lf[fh]]
    uv_corners = uv[lf[fh]]
    q0, q1 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    st0, st1 = uv_corners[:, 1] - uv_corners[:, 0], uv_corners[:, 2] - uv_corners[:, 0]
    orientation = torch.sign((N * torch.cross(q0, q1, dim=-1)).sum(-1, keepdim=True))
    q1perp = torch.cross(q1, N, dim=-1)
    q0perp = torch.cross(N, q0, dim=-1)
    T = (q1perp * st0[:, 0:1] + q0perp * st1[:, 0:1]) * orientation
    B = (q1perp * st0[:, 1:2] + q0perp * st1[:, 1:2]) * orientation
    det = torch.maximum((T * T).sum(-1), (B * B).sum(-1))
    scale = torch.where(det > 0.0, det.clamp_min(1e-30).rsqrt(), torch.zeros_like(det))[:, None]
    return T * scale, -B * scale


def _vertex_tangent_frame(mesh, n, vnorms, model_transform, dev):
    """Per-vertex (tangent, bitangent) from the mesh's glTF tangents, as three.js builds vTangent and
    vBitangent = cross(normal, tangent) * w; None without tangents."""
    tangents = getattr(mesh, "tangents", None)
    if tangents is None:
        return None
    tangents = (tangents[0] if tangents.ndim == 3 else tangents)[:n].to(dev).float()
    direction = tangents[:, :3]
    if model_transform is not None:
        direction = (_apply_model_transform(direction, model_transform)
                     - _apply_model_transform(torch.zeros_like(direction), model_transform))
    direction = torch.nn.functional.normalize(direction, dim=-1, eps=1e-6)
    handedness = torch.where(tangents[:, 3:4] < 0.0, -1.0, 1.0)
    bitangent = torch.nn.functional.normalize(torch.cross(vnorms, direction, dim=-1) * handedness, dim=-1,
                                              eps=1e-6)
    return direction, bitangent


def _render_mesh_surface(mesh, resolved, n, lv, lf, tri, bvh, model_transform, texture, light_info, dev):
    """RenderMesh's per-hit colouring when the mesh has several materials or light_info is connected; None keeps
    the single-texture / vertex-colour / clay paths of _render_view. Lit surfaces are shaded as three.js r186
    MeshStandardMaterial (lighting.PhysicalSurface) with the material's metalness, roughness and normal map, and
    the emitted radiance added after lighting (outgoingLight = diffuse + specular + totalEmissiveRadiance).
    Materials missing a factor use the value Save GLB writes, so the render matches the saved file in the viewer;
    a texture override and vertex colour mode render as Save GLB exports textured / coloured meshes (metalness 0,
    roughness 1), solid as the viewer's clay material."""
    if resolved not in ("texture", "vertex colors", "solid"):
        return None
    slot_ids = getattr(mesh, "face_material_ids", None)
    slots = getattr(mesh, "material_slots", None)
    use_slots = (resolved == "texture" and texture is None and slots and slot_ids is not None
                 and slot_ids.shape[-1] == lf.shape[0])
    if light_info is None and not use_slots:
        return None

    uv = mesh.uvs[0, :n] if mesh.uvs is not None and mesh.uvs.ndim == 3 else mesh.uvs
    if uv is not None and texture is not None:
        uv = torch.from_numpy(_normalize_uvs_to_unit(uv[:n].cpu().numpy()))
    uv = uv[:n].to(dev).float() if uv is not None else None
    face_slots = slot_ids.reshape(-1, slot_ids.shape[-1])[0].to(dev) if use_slots else None
    tex = (texture.clamp(0.0, 1.0) if texture is not None else mesh.texture)
    vertex_colors = getattr(mesh, "vertex_colors", None)

    material = getattr(mesh, "material", None) or {}
    own_material = texture is None and getattr(mesh, "material", None) is not None
    base_factor = material.get("base_color_factor", (1.0, 1.0, 1.0)) if own_material else (1.0, 1.0, 1.0)
    emissive_factor = (torch.as_tensor(material.get("emissive_factor", (0.0, 0.0, 0.0)) if own_material
                                       else (0.0, 0.0, 0.0), dtype=torch.float32)
                       * float(material.get("emissive_strength", 1.0)))
    emissive_map = mesh.emissive[0] if getattr(mesh, "emissive", None) is not None and texture is None else None
    base_wrap = tuple(material.get("base_color_wrap", GLTF_REPEAT)) if own_material else None
    emissive_wrap = tuple(material.get("emissive_wrap", GLTF_REPEAT))
    mesh_unlit = bool(getattr(mesh, "unlit", False))

    def own_map(name):
        maps = getattr(mesh, name, None)
        usable = maps is not None and texture is None and uv is not None and resolved == "texture"
        return maps[0] if usable else None

    mr_map = own_map("metallic_roughness")
    normal_map = own_map("normal_map")
    occlusion_map = mr_map if bool(getattr(mesh, "occlusion_in_mr", False)) else None
    textured = resolved == "texture" and tex is not None and uv is not None
    if resolved == "solid":
        metallic_factor, roughness_factor = VIEWER_CLAY_METALNESS, VIEWER_CLAY_ROUGHNESS
    elif texture is not None or resolved == "vertex colors":
        metallic_factor, roughness_factor = 0.0, 1.0
    else:
        auto_roughness = 1.0 if mr_map is not None or textured or vertex_colors is not None else 0.5
        metallic_factor = _auto_pbr_factor(material, "metallic_factor", 1.0 if mr_map is not None else 0.0)
        roughness_factor = _auto_pbr_factor(material, "roughness_factor", auto_roughness)

    vertex_rgb = ((vertex_colors[0] if vertex_colors.ndim == 3 else vertex_colors)[:n, :3].to(dev).float()
                  .clamp(0.0, 1.0) if vertex_colors is not None else None)

    def times_vertex_colors(albedo, fh, bary):
        if vertex_rgb is None:
            return albedo
        return albedo * (bary[:, :, None] * vertex_rgb[lf[fh]]).sum(1)

    mip_textures = _MipTextures(dev)
    base_map = tex[0] if textured else None

    def own_filter(name):
        """The glTF filter of the mesh's own texture; Save GLB's under a texture override."""
        return tuple(material.get(f"{name}_filter", SAVE_GLB_FILTER)) if texture is None else SAVE_GLB_FILTER

    def base_surface(fh, bary, neighbour_rays):
        """(albedo, unlit, emission, metalness, roughness, tangent-space normal, ambient occlusion) per hit,
        textures sampled with the UV derivatives towards the 2x2-quad neighbours."""
        count = fh.shape[0]
        none = torch.zeros((count, 3), device=dev)
        unlit = torch.full((count,), mesh_unlit, dtype=torch.bool, device=dev)
        uvh = (bary[:, :, None] * uv[lf[fh]]).sum(1) if uv is not None else None
        uv_grad = ([(b[:, :, None] * uv[lf[fh]]).sum(1) - uvh for b in _neighbour_barycentrics(tri[fh], neighbour_rays)]
                   if uv is not None else None)
        sampling = {"sampler": mip_textures, "uv_grad": uv_grad}
        if use_slots:
            albedo, slot_unlit, emission, *shading = _material_slot_surface(slots, face_slots[fh], uvh, dev,
                                                                            **sampling)
            return times_vertex_colors(albedo, fh, bary), slot_unlit, emission, *shading
        metalness, roughness = _metalness_roughness(metallic_factor, roughness_factor, mr_map, uvh, count, dev,
                                                    tuple(material.get("metallic_roughness_wrap", GLTF_REPEAT)),
                                                    **sampling, texture_filter=own_filter("metallic_roughness"))
        normal = _tangent_space_normal(normal_map, material.get("normal_scale", 1.0), uvh, count, dev,
                                       tuple(material.get("normal_wrap", GLTF_REPEAT)), **sampling,
                                       texture_filter=own_filter("normal"))
        occlusion = _occlusion(occlusion_map, material.get("occlusion_strength", 1.0), uvh, count, dev,
                               tuple(material.get("metallic_roughness_wrap", GLTF_REPEAT)), **sampling,
                               texture_filter=own_filter("metallic_roughness"))
        shading = (metalness, roughness, normal, occlusion)
        if resolved == "texture" and (textured or own_material):
            emission = (_factor_times_texture(emissive_factor, emissive_map, uvh, count, dev, emissive_wrap,
                                              **sampling, texture_filter=own_filter("emissive"))
                        if bool(emissive_factor.any()) else none)
            albedo = _factor_times_texture(base_factor, base_map, uvh, count, dev, base_wrap, **sampling,
                                           texture_filter=own_filter("base_color"))
            albedo = times_vertex_colors(albedo, fh, bary) if own_material else albedo
            return albedo, unlit, emission, *shading
        if resolved == "vertex colors" and vertex_rgb is not None:
            return (bary[:, :, None] * vertex_rgb[lf[fh]]).sum(1), unlit, none, *shading
        clay = srgb_to_linear(torch.full((3,), RENDER_MESH_CLAY_SRGB, device=dev))
        return clay.expand(count, 3), torch.zeros_like(unlit), none, *shading

    if light_info is None:
        def surface(fh, bary, ray_dir, footprint):
            return linear_to_srgb(base_surface(fh, bary, footprint[0])[0])
        return surface

    lights = [normalize_light(light) for light in light_info_lights(light_info)]
    environment = normalize_environment(light_info.get("environment"))
    normals = getattr(mesh, "normals", None)
    if normals is not None:
        vnorms = (normals[0] if normals.ndim == 3 else normals)[:n].to(dev).float()
        if model_transform is not None:
            vnorms = _apply_model_transform(vnorms, model_transform, is_normal=True)
    else:
        vnorms = _compute_vertex_normals(lv, lf, weld=False)
    normal_mapped = normal_map is not None or (
        use_slots and uv is not None and any(slot.get("normal_map") is not None for slot in slots))
    vertex_frame = _vertex_tangent_frame(mesh, n, vnorms, model_transform, dev) if normal_mapped else None

    def interpolate_unit(values, fh, bary):
        return torch.nn.functional.normalize((bary[:, :, None] * values[lf[fh]]).sum(1), dim=-1, eps=1e-6)

    def shading_normal(fh, bary, geometric, facing, tangent_normal):
        """three.js normal_fragment_begin + normal_fragment_maps: tbn * mapN, T and B flipped with the face."""
        if not normal_mapped:
            return geometric
        if vertex_frame is not None:
            T, B = interpolate_unit(vertex_frame[0], fh, bary), interpolate_unit(vertex_frame[1], fh, bary)
        else:
            T, B = _derivative_tangent_frame(lv, lf, uv, fh, geometric)
        mapped = (T * facing * tangent_normal[:, 0:1] + B * facing * tangent_normal[:, 1:2]
                  + geometric * tangent_normal[:, 2:3])
        return torch.nn.functional.normalize(mapped, dim=-1, eps=1e-6)

    def surface(fh, bary, ray_dir, footprint):
        neighbour_rays, view_basis = footprint
        albedo, unlit, emission, metalness, roughness, tangent_normal, occlusion = base_surface(
            fh, bary, neighbour_rays)
        point = (bary[:, :, None] * tri[fh]).sum(1)
        geometric = interpolate_unit(vnorms, fh, bary)
        facing = torch.where((geometric * ray_dir).sum(-1, keepdim=True) > 0.0, -1.0, 1.0)
        geometric = geometric * facing
        normal = shading_normal(fh, bary, geometric, facing, tangent_normal)
        view = -torch.nn.functional.normalize(ray_dir, dim=-1, eps=1e-6)
        geometry_roughness = _geometry_roughness(
            tri[fh], lambda b: interpolate_unit(vnorms, fh, b) * facing, geometric, neighbour_rays, view_basis)
        material_surface = PhysicalSurface(albedo, metalness, roughness, normal, view, geometry_roughness)
        radiance = material_surface.ambient(environment_contribution(environment, normal, dev), occlusion)
        for light in lights:
            comfy.model_management.throw_exception_if_processing_interrupted()
            radiance = radiance + material_surface.direct(*light_contribution(
                light, point, normal, tri, bvh, dev, RENDER_MESH_SHADOW_SAMPLES, geometric_normal=geometric))
        lit = torch.where(unlit[:, None], albedo, radiance + emission)
        return linear_to_srgb(lit)
    return surface


class RenderMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="RenderMesh",
            display_name="Render Mesh",
            search_aliases=["mesh to image", "render mesh", "preview textured mesh", "multiview render"],
            category="3d/mesh",
            description=(
                "Renders a mesh, one image per camera. Cameras come from a Load3D / Preview3D viewer (with its "
                "model transform), Create Camera Info or Create Camera Orbit; without one, an auto-framed front view."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Combo.Input("mode", options=["auto", "texture", "vertex colors", "solid", "normal", "world normal", "depth"],
                               tooltip="What to render. auto: texture if present, else vertex colours, else shaded clay. "
                                       "normal: view-space normals. world normal: world-space normals turned with the first "
                                       "camera's yaw, as if the mesh turned instead of the camera."),
                IO.Int.Input("width", default=1024, min=64, max=4096, step=8),
                IO.Int.Input("height", default=1024, min=64, max=4096, step=8),
                IO.Color.Input("background", default="#000000"),
                IO.Load3DModelInfo.Input("model_3d_info", optional=True,
                                         tooltip="Model transform from the same Load3D / Preview3D viewer. "
                                                 "Connect it with camera_info to match the viewer framing."),
                IO.Load3DCamera.Input("camera_info", optional=True,
                                      tooltip="One camera, or a list from Create Camera Orbit / Batch Cameras. "
                                              "None: an auto-framed front view."),
                IO.Image.Input("texture", optional=True,
                               tooltip="Shown instead of the mesh's own texture, e.g. a Bake Texture From Views output "
                                       "without Apply Texture to Mesh."),
                IO.Load3DLightInfo.Input("light_info", optional=True,
                                         tooltip="Lights from Load 3D (Advanced) or Create Light Info. When connected, "
                                                 "texture, vertex colors and solid modes are lit (Lambert shading, "
                                                 "shadows, environment) as in the three.js viewer; without it they "
                                                 "show the colours as-is."),
            ],
            outputs=[IO.Image.Output(display_name="image"), IO.Mask.Output(display_name="mask")],
        )

    @classmethod
    def execute(cls, mesh, mode, width, height, background, model_3d_info=None, camera_info=None, texture=None,
                light_info=None):
        if int(mesh.vertices.shape[0]) > 1:
            logging.warning("RenderMesh: one item per batch only; using the first of %d.", int(mesh.vertices.shape[0]))
        dev = comfy.model_management.get_torch_device()
        v_i, f_i, *_ = get_mesh_batch_item(mesh, 0)
        n = int(v_i.shape[0])
        lv = v_i.to(dev).float()
        lf = f_i.to(dev).long()
        model_transform = model_3d_info[0] if model_3d_info else None
        if model_transform is not None:
            lv = _apply_model_transform(lv, model_transform)

        def _item(attr):  # first-item, length-n view of a mesh attr
            a = getattr(mesh, attr, None)
            if a is None:
                return None
            return (a[0] if (isinstance(a, list) or a.ndim == 3) else a)[:n].to(dev).float()

        tex, uvs = mesh.texture, mesh.uvs
        if texture is not None:
            tex = texture.clamp(0.0, 1.0)
        have_tex = tex is not None and uvs is not None
        have_vc = getattr(mesh, "vertex_colors", None) is not None
        have_slots = texture is None and bool(getattr(mesh, "material_slots", None))
        have_lit_material = light_info is not None and getattr(mesh, "material", None) is not None
        resolved = mode
        if resolved == "auto":
            resolved = ("texture" if have_tex or have_slots or have_lit_material
                        else ("vertex colors" if have_vc else "solid"))

        uv = texture_hwc = vcols = vnorms = texture_filter = None
        render_normal = None
        if resolved == "texture" and have_tex:
            uv = uvs[0, :n] if uvs.ndim == 3 else uvs[:n]
            if texture is not None:   # the UVs the bake sampled with, as Apply Texture to Mesh stores them
                uv = torch.from_numpy(_normalize_uvs_to_unit(uv.cpu().numpy()))
            uv = uv.to(dev).float()
            texture_hwc = tex[0].to(dev).float()
            if texture is None and getattr(mesh, "material", None):
                texture_filter = tuple(mesh.material.get("base_color_filter", SAVE_GLB_FILTER))
        elif resolved == "vertex colors" and have_vc:
            # glTF COLOR_0 is linear (PaintMesh stores pow(srgb, 2.2)); to sRGB so it isn't dark.
            vcols = _item("vertex_colors")[:, :3].clamp(0.0, 1.0).pow(1.0 / 2.2)
        elif resolved in ("normal", "world normal"):
            vnorms = _item("normals")  # smooth if present, else face normals
            if vnorms is not None and model_transform is not None:
                vnorms = _apply_model_transform(vnorms, model_transform, is_normal=True)

        tri = lv[lf]
        bvh = _build_triangle_bvh(tri)
        surface = _render_mesh_surface(mesh, resolved, n, lv, lf, tri, bvh, model_transform, texture, light_info, dev)
        # Camera from a Load3D / Preview3D viewer (three.js Y-up, same frame as the mesh), else auto-framed front view.
        cameras = _mesh_view_cameras(camera_info, lv)
        if resolved == "world normal":
            # World axes turned by the first camera's yaw. Its right vector tilts when a near-vertical view falls back
            # to +Z up, so take the horizontal right of its forward and keep the basis vector only when that is degenerate.
            f, r = _mesh_view_camera(cameras[0], dev)[1:3]
            y = f.new_tensor([0.0, 1.0, 0.0])
            x = torch.cross(f, y, dim=-1)
            x = torch.nn.functional.normalize(x, dim=-1, eps=1e-6) if float(x.norm()) > 1e-6 else r
            render_normal = torch.stack([x, y, torch.cross(x, y, dim=-1)])

        H, W = int(height), int(width)
        bg = background.lstrip("#")
        bg_rgb = torch.tensor([int(bg[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], device=dev)
        idev, idtype = comfy.model_management.intermediate_device(), comfy.model_management.intermediate_dtype()
        pbar = comfy.utils.ProgressBar(len(cameras))
        imgs, masks = [], []
        for cam in cameras:
            eye, f, r, u, fov_rad, ortho_half = _mesh_view_camera(cam, dev)
            if resolved == "normal":
                render_normal = torch.stack([r, u, -f])
            img, hit, depth = _render_view(tri, bvh, uv, lf, texture_hwc, eye, f, r, u, fov_rad, H, W,
                                           vertex_colors=vcols, vertex_normals=vnorms, render_normal=render_normal,
                                           ortho_half=ortho_half, surface=surface, texture_filter=texture_filter)

            if resolved == "depth":
                img = torch.zeros_like(img)
                if bool(hit.any()):
                    dh = depth[hit]
                    rng = max(float(dh.max()) - float(dh.min()), 1e-6)
                    norm = ((float(dh.max()) - depth) / rng).clamp(0.0, 1.0)  # near (small depth) = white
                    img = torch.where(hit[..., None], norm[..., None].expand(-1, -1, 3), img)

            imgs.append(torch.where(hit[..., None], img.clamp(0.0, 1.0), bg_rgb).to(idev, idtype))
            masks.append(hit.to(idev, idtype))
            pbar.update(1)
        return IO.NodeOutput(torch.stack(imgs), torch.stack(masks))


def _views_depth(tri, bvh, views, H, W, tick):
    """[V,H,W] hit distance along each pixel ray of `views` (eye, f, r, u, fov, ortho_half), inf on background.
    Small views are cast together, up to 1 << 22 rays: the torch BVH walk is launch-bound. Calls tick(n) after
    each n views."""
    per = max(1, (1 << 22) // (H * W))
    out = []
    for g in range(0, len(views), per):
        rays = [_view_rays(eye, f, r, u, fov, H, W, oh) for eye, f, r, u, fov, oh in views[g:g + per]]
        t_hit, _, hit = _closest_hit_rays_bvh(torch.cat([ray[0] for ray in rays]), torch.cat([ray[1] for ray in rays]), tri, bvh, tmin=1e-5, tmax=1e30)
        out.append(torch.where(hit, t_hit, float("inf")).view(-1, H, W))
        tick(len(rays))
    return torch.cat(out)


def _surface_sample(view, view_depth, fx, fy, dist, tol, keep):
    """Sample view [H,W,C] at pixel coords (fx, fy), pixel centres on integers, from only the taps whose
    `view_depth` [Hd,Wd] is within `tol` of `dist` (they show this surface), so occluders and background never
    bleed in: bicubic where the whole 4x4 footprint does, else bilinear renormalised over those taps. `keep`
    [H,W] bool also drops pixels. Returns (values [K,C], coverage [K]), coverage being the bilinear weight on
    surface taps."""
    H, W, C = view.shape
    Hd, Wd = view_depth.shape
    flat, dflat = view.reshape(-1, C), view_depth.reshape(-1)
    kflat = keep.reshape(-1) if keep is not None else None
    x0, y0 = fx.floor(), fy.floor()
    tx, ty = fx - x0, fy - y0
    x0, y0 = x0.long(), y0.long()

    def cubic(t):                                 # torch's bicubic kernel (A = -0.75), taps -1..2
        a = -0.75
        w0 = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
        w1 = ((a + 2) * t - (a + 3)) * t * t + 1
        w2 = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1
        return w0, w1, w2, 1 - w0 - w1 - w2

    cx, cy = cubic(tx), cubic(ty)
    bic = torch.zeros((fx.shape[0], C), device=view.device)
    lin = torch.zeros_like(bic)
    cov = torch.zeros_like(fx)
    clean = torch.ones_like(fx, dtype=torch.bool)
    cols = []
    for ox in (-1, 0, 1, 2):
        ix = (x0 + ox).clamp(0, W - 1)
        cols.append((ix, ((ix + 0.5) * (Wd / W)).long().clamp_(max=Wd - 1)))
    for j, oy in enumerate((-1, 0, 1, 2)):
        iy = (y0 + oy).clamp(0, H - 1)
        row, drow = iy * W, ((iy + 0.5) * (Hd / H)).long().clamp_(max=Hd - 1) * Wd
        for k, (ix, dx) in enumerate(cols):
            same = (dflat[drow + dx] - dist).abs() <= tol
            if kflat is not None:
                same &= kflat[row + ix]
            v = flat[row + ix]
            bic.addcmul_((cy[j] * cx[k])[:, None], v)
            clean &= same
            if j in (1, 2) and k in (1, 2):
                wl = (ty if oy else 1 - ty) * (tx if k == 2 else 1 - tx) * same
                lin.addcmul_(wl[:, None], v)
                cov += wl
    return torch.where(clean[:, None], bic, lin / cov.clamp_min(1e-6)[:, None]), cov


def _depth_edges(depth, px):
    """[V,H,W] bool: the background and both sides of depth jumps (silhouettes, occlusion edges) of `depth`
    [V,H,W]. `px` [V,H,W] is the world size of a pixel at each depth."""
    edge = ~torch.isfinite(depth)
    jump_y = (depth[:, 1:] - depth[:, :-1]).abs() > 8.0 * torch.maximum(px[:, 1:], px[:, :-1])
    jump_x = (depth[:, :, 1:] - depth[:, :, :-1]).abs() > 8.0 * torch.maximum(px[:, :, 1:], px[:, :, :-1])
    edge[:, 1:] |= jump_y
    edge[:, :-1] |= jump_y
    edge[:, :, 1:] |= jump_x
    edge[:, :, :-1] |= jump_x
    return edge


def _background_rim_keep(view, outside, edge, rim=0.012):
    """[H,W] bool of `view` [H,W,3], False on background-coloured pixels within `rim` (fraction of the height) of
    `edge` [Hd,Wd] and inside the silhouette: edit models often draw outlines a little inside the true ones and
    leave the gap as background. The background colour is the ring just outside the silhouette (`outside`
    [Hd,Wd]); None when that ring is not uniform or there is no silhouette."""
    H, W, _ = view.shape
    if not bool(outside.any()) or bool(outside.all()):
        return None
    k = 2 * max(1, round(rim * outside.shape[0])) + 1

    def near(m):                                  # k x k dilation, separable
        m = torch.nn.functional.max_pool2d(m[None, None].float(), (k, 1), stride=1, padding=(k // 2, 0))
        m = torch.nn.functional.max_pool2d(m, (1, k), stride=1, padding=(0, k // 2))
        return torch.nn.functional.interpolate(m, size=(H, W), mode="nearest")[0, 0] > 0

    out = torch.nn.functional.interpolate(outside[None, None].float(), size=(H, W), mode="nearest")[0, 0] > 0
    ring = view[near(~outside) & out]
    bg = ring.median(0).values
    if float(((ring - bg).abs().amax(-1) < 0.1).float().mean()) < 0.75:
        return None
    return ~(near(edge) & ~out & ((view - bg).abs().amax(-1) < 0.1))


def _edge_fade(edge, width):
    """[V,H,W] weight easing from 0 to 1 over `width` px away from `edge` [V,H,W], where edited or upscaled
    views tend to halo or shift."""
    e = edge[:, None].float()
    acc = torch.zeros_like(e)
    for _ in range(width):                        # chessboard distance to the nearest edge, capped at width
        e = torch.nn.functional.max_pool2d(e, 3, stride=1, padding=1)
        acc += 1.0 - e
    w = acc[:, 0] / width
    return w * w * (3.0 - 2.0 * w)


def _fill_vertex_colors(lv, lf, col, known):
    """Grow per-vertex colours [N,3] from `known` vertices across mesh edges, one ring at a time, each new
    vertex taking the mean of its coloured neighbours. Coincident vertices (UV-seam copies) share a colour.
    Returns (col, known); vertices in components with no known vertex stay unknown."""
    lo = lv.amin(0)
    q = ((lv - lo) / (float((lv.amax(0) - lo).max().clamp_min(1e-9)) * 1e-5)).round().long()
    _, g = torch.unique(q, dim=0, return_inverse=True)
    G = int(g.max()) + 1
    gcnt = torch.bincount(g[known], minlength=G).float()
    gcol = torch.zeros((G, 3), device=lv.device).index_add_(0, g[known], col[known]) / gcnt.clamp_min(1.0)[:, None]
    gk = gcnt > 0
    e = g[lf]
    src = torch.cat([e[:, 0], e[:, 1], e[:, 2], e[:, 1], e[:, 2], e[:, 0]])
    dst = torch.cat([e[:, 1], e[:, 2], e[:, 0], e[:, 0], e[:, 1], e[:, 2]])
    while True:
        keep = ~gk[dst]
        src, dst = src[keep], dst[keep]
        m = gk[src]
        if not bool(m.any()):
            break
        s, d = src[m], dst[m]
        cnt = torch.bincount(d, minlength=G).float()
        acc = torch.zeros((G, 3), device=lv.device).index_add_(0, d, gcol[s])
        new = cnt > 0
        gcol = torch.where(new[:, None], acc / cnt.clamp_min(1.0)[:, None], gcol)
        gk |= new
    return gcol[g], gk[g]


def _bake_texture_from_views(lv, lf, uv, normals, base_texture, base_vcol, images, masks, cameras, resolution,
                             blend_exponent, chunk=1 << 22, depth_res=2048):
    """Back-project views into the UV atlas. Each texel's surface point samples every view that shows it (not
    from background-coloured gaps an edit left along edges), weighted by coverage * edge fade * cos(view angle)^blend_exponent * mask, and the blend is composited over
    the base colour (texture, else vertex colours) by the best view's coverage. Without a base, texels no view
    sees get colour grown over the surface from the seen vertices. Returns the [H,W,3] texture and the [H,W]
    confidence (best view's coverage * edge fade * cos) as numpy."""
    dev = lv.device
    steps = 2 * len(cameras) + 2      # rasterize, visibility per view, projection per view, fill
    tq = tqdm(total=steps, desc="Bake texture from views", leave=False)
    pbar = comfy.utils.ProgressBar(steps)

    def tick(stage, n=1):
        tq.set_postfix_str(stage)
        tq.update(n)
        pbar.update(n)

    uv_np = _normalize_uvs_to_unit(uv.cpu().numpy(), log_prefix="[BakeTextureFromViews]  ")
    face_idx, bary, cov = _rasterize_uv_barycentric(lf.cpu().numpy(), uv_np, resolution)
    tick("rasterize")
    fv = lf[face_idx[cov]]                        # [K,3] vertex ids of each covered texel's face
    b = bary[cov][:, :, None]
    del face_idx, bary
    P = (b * lv[fv]).sum(1)
    N = torch.nn.functional.normalize((b * normals[fv]).sum(1), dim=-1, eps=1e-6)
    Kt = P.shape[0]
    if base_texture is not None or base_vcol is not None:
        base = (_sample_image01(base_texture, (b * uv[fv]).sum(1)) if base_texture is not None
                else (b * base_vcol[fv]).sum(1))
        del fv, b
    else:
        base = None
        # Project the vertices too: their colours seed the surface fill of texels no view sees.
        P = torch.cat([P, lv])
        N = torch.cat([N, torch.nn.functional.normalize(normals, dim=-1, eps=1e-6)])

    K = P.shape[0]
    num = torch.zeros((K, 3), device=dev)
    den = torch.zeros(K, device=dev)
    alpha = torch.zeros(K, device=dev)
    conf = torch.zeros(K, device=dev)
    tri = lv[lf]
    bvh = _build_triangle_bvh(tri)
    H, W = int(images.shape[1]), int(images.shape[2])
    views = [_mesh_view_camera(cam, dev) for cam in cameras]
    # Visibility is cast at most depth_res px: upscaled views add colour detail, not geometry.
    ds = min(1.0, depth_res / max(H, W))
    Hd, Wd = max(1, round(H * ds)), max(1, round(W * ds))
    depth = _views_depth(tri, bvh, views, Hd, Wd, lambda n: tick("visibility", n))
    # Views lose weight near their own silhouettes and occlusion edges (never to zero: a texel only one
    # view sees keeps it), so overlapping views take over where an edit's edges may not line up.
    px = torch.stack([d * (2.0 * math.tan(0.5 * fov) / Hd) if oh is None else torch.full_like(d, 2.0 * oh / Hd)
                      for d, (_, _, _, _, fov, oh) in zip(depth, views)])
    edges = _depth_edges(depth, px)
    fades = _edge_fade(edges, 12).clamp_min_(1e-3)
    for i, (eye, f, r, u, fov, ortho_half) in enumerate(views):
        tn = math.tan(0.5 * fov)
        view = images[i, ..., :3].to(dev).float()
        keep = _background_rim_keep(view, ~torch.isfinite(depth[i]), edges[i])
        if masks is not None:
            m = torch.nn.functional.interpolate(masks[i][None, None].to(dev).float(), size=(H, W), mode="bilinear")
            view = torch.cat([view, m[0, 0, :, :, None]], dim=-1)

        for s in range(0, K, chunk):
            e = min(s + chunk, K)
            rel = P[s:e] - eye
            z = rel @ f
            if ortho_half is None:
                dist = rel.norm(dim=-1)
                gx = (rel @ r) / (z * tn * W / H)
                gy = (rel @ u) / (z * tn)
                cos = -(N[s:e] * rel).sum(-1) / dist
                px_p = z * (2.0 * tn / Hd)
            else:
                dist = z
                gx = (rel @ r) / (ortho_half * W / H)
                gy = (rel @ u) / ortho_half
                cos = -(N[s:e] @ f)
                px_p = torch.full_like(z, 2.0 * ortho_half / Hd)
            sel = ((z > 0) & (gx.abs() < 1.0) & (gy.abs() < 1.0) & (cos > 0)).nonzero(as_tuple=True)[0]
            cs = cos[sel]
            # Depth tolerance: the surface's depth change across the bicubic footprint at this view angle.
            tan = (1.0 - cs.square()).clamp_min(0.0).sqrt() / cs.clamp_min(0.05)
            vals, gate = _surface_sample(view, depth[i], (gx[sel] + 1.0) * (0.5 * W) - 0.5, (1.0 - gy[sel]) * (0.5 * H) - 0.5,
                                         dist[sel], 2.5 * px_p[sel] * (1.0 + tan) + 1e-4 * dist[sel], keep)
            if masks is not None:
                gate = gate * vals[:, 3].clamp(0.0, 1.0)
            faded = gate * torch.nn.functional.grid_sample(fades[i][None, None], torch.stack([gx[sel], -gy[sel]], dim=-1).view(1, 1, -1, 2),
                                                           mode="bilinear", align_corners=False, padding_mode="border")[0, 0, 0]
            w = faded * cs.pow(blend_exponent)
            idx = sel + s
            num.index_add_(0, idx, w[:, None] * vals[:, :3])
            den.index_add_(0, idx, w)
            ramp = ((cs - 0.1) / 0.4).clamp(0.0, 1.0)     # grazing views fade back to the base
            alpha[idx] = torch.maximum(alpha[idx], gate * ramp * ramp * (3.0 - 2.0 * ramp))
            conf[idx] = torch.maximum(conf[idx], faded * cs)
        tick("project")

    seen = den > 0
    proj = num / torch.where(seen, den, 1.0)[:, None]     # cos^k weights get tiny at grazing views; no clamp
    fill = cov
    if base is not None:
        out = torch.where(seen[:, None], torch.lerp(base, proj, alpha[:, None]), base)
    else:
        vcol, vknown = _fill_vertex_colors(lv, lf, proj[Kt:], seen[Kt:])
        out, filled = proj[:Kt], seen[:Kt].clone()
        un = ~filled
        w = b[un, :, 0] * vknown[fv[un]]
        out[un] = (w[:, :, None] * vcol[fv[un]]).sum(1) / w.sum(1, keepdim=True).clamp_min(1e-12)
        filled[un] = w.sum(1) > 0
        fill = cov.clone()
        fill[cov] = filled                            # the rest (unseen components) and the gutter: nearest texel
    tex = torch.zeros((resolution, resolution, 4), device=dev)
    tex[cov] = torch.cat([out.clamp(0.0, 1.0), conf[:Kt, None]], dim=-1)
    tex = _jfa_fill(tex, fill)                        # UV gutter: nearest texel, so seams don't pull in black
    tex[..., 3][cov] = conf[:Kt]                      # the fill grows colour only: unseen islands keep confidence 0
    tick("fill")
    tq.close()
    return tex[..., :3].contiguous(), tex[..., 3].contiguous()


class BakeTextureFromViews(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="BakeTextureFromViews",
            display_name="Bake Texture From Views",
            search_aliases=["project texture", "reproject views", "multiview bake", "texture projection", "rebake texture"],
            category="3d/texturing",
            description=(
                "Projects images back onto the mesh's UV layout: render with Render Mesh, edit or regenerate the "
                "images, then bake them with the same mesh and cameras. Texels no view covers keep the mesh's own "
                "texture (or vertex colours). Outputs the baked texture image for Apply Texture to Mesh and a confidence mask "
                "of how well the views saw each texel. Renders made with a viewer model transform do not line up."
            ),
            inputs=[
                IO.Mesh.Input("mesh", tooltip="The UV-unwrapped mesh that was rendered."),
                IO.Image.Input("images", tooltip="One image per camera, in camera order (Batch Images). Any resolution "
                                                 "with the render's aspect ratio; higher gives a sharper bake."),
                IO.Load3DCamera.Input("camera_info", optional=True,
                                      tooltip="The cameras the images were rendered with, as connected to Render Mesh. "
                                              "Join rigs with Batch Cameras. None: Render Mesh's auto-framed front view."),
                IO.Int.Input("resolution", default=0, min=0, max=8192, step=64,
                             tooltip="Square texture resolution. 0 = the mesh's current texture size (2048 if it "
                                     "has none); otherwise the current texture is resampled to it."),
                IO.Float.Input("blend_exponent", default=4.0, min=0.0, max=32.0, step=0.5, advanced=True,
                               tooltip="Views are weighted by cos(view angle)^exponent. Higher favours the most "
                                       "head-on view (sharper, harder seams); lower averages more views (softer)."),
                IO.Boolean.Input("fill_unseen", default=False,
                                 tooltip="Texels no view sees take colour grown from the seen surface instead of the "
                                         "mesh's own texture or vertex colours. For views that replace the whole texture."),
                IO.Mask.Input("mask", optional=True,
                              tooltip="Edited areas per view; only masked pixels are projected. A single mask "
                                      "applies to every view."),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.Mask.Output(display_name="confidence",
                               tooltip="Per texel, how head-on the best view saw it, 0 = unseen. Render it as the "
                                       "texture from another rig to see what those views still need to cover."),
            ],
        )

    @classmethod
    def execute(cls, mesh, images, resolution, blend_exponent, fill_unseen=False, camera_info=None, mask=None):
        if mesh.uvs is None:
            raise ValueError("BakeTextureFromViews: mesh has no UVs. Connect the UV-unwrapped mesh that was rendered.")
        if int(mesh.vertices.shape[0]) > 1:
            logging.warning("BakeTextureFromViews: one item per batch only; using the first of %d.", int(mesh.vertices.shape[0]))

        if resolution == 0:
            resolution = max(int(mesh.texture.shape[1]), int(mesh.texture.shape[2])) if mesh.texture is not None else 2048
        v_i, f_i, colors_i, uvs_i, normals_i = get_mesh_batch_item(mesh, 0)
        if f_i.numel() == 0:
            raise ValueError("BakeTextureFromViews: the mesh has no faces.")
        dev = comfy.model_management.get_torch_device()
        _prepare_gpu_mesh_processing(dev, max(resolution * resolution * 256, int(f_i.shape[0]) * 512))  # measured 140-200 B/texel
        lv, lf = v_i.to(dev).float(), f_i.to(dev).long()
        views = _mesh_view_cameras(camera_info, lv)
        if int(images.shape[0]) != len(views):
            raise ValueError(f"BakeTextureFromViews: {int(images.shape[0])} images for {len(views)} cameras; "
                             "connect one image per rendered view, in camera order.")
        if mask is not None:
            mask = mask if mask.ndim == 3 else mask[None]
            if int(mask.shape[0]) == 1:
                mask = mask.expand(len(views), -1, -1)
            elif int(mask.shape[0]) != len(views):
                raise ValueError(f"BakeTextureFromViews: {int(mask.shape[0])} masks for {len(views)} cameras.")
        normals = normals_i.to(dev).float() if normals_i is not None else _compute_vertex_normals(lv, lf)
        base_texture = mesh.texture[0].to(dev).float() if mesh.texture is not None and not fill_unseen else None
        # glTF COLOR_0 is linear (PaintMesh stores pow(srgb, 2.2)); back to sRGB like RenderMesh shows it.
        base_vcol = colors_i[:, :3].to(dev).float().clamp(0.0, 1.0).pow(1.0 / 2.2) if colors_i is not None and not fill_unseen else None

        tex, conf = _bake_texture_from_views(lv, lf, uvs_i.to(dev).float(), normals, base_texture, base_vcol, images, mask,
                                             views, int(resolution), float(blend_exponent))
        idev = comfy.model_management.intermediate_device()
        return IO.NodeOutput(tex[None].to(idev), conf[None].to(idev))


def _fill_holes_v2_gpu(verts, faces, max_perimeter, colors=None, fill_chains=False, max_verts=16):
    # Bidirectional (not pointer-doubling) CC labeling so low-id chains propagate
    # backward. Cycles-only by default; fill_chains=True opts into noisy chain fills.
    device = verts.device
    V = verts.shape[0]
    dtype = verts.dtype

    e_all = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    e_sorted, _ = e_all.sort(dim=1)
    packed = e_sorted[:, 0].long() * V + e_sorted[:, 1].long()
    unique_packed, counts = torch.unique(packed, return_counts=True)
    boundary_packed = unique_packed[counts == 1]
    if boundary_packed.numel() == 0:
        return verts, faces, colors, 0
    is_b = torch.isin(packed, boundary_packed)

    b_directed = e_all[is_b]
    src = b_directed[:, 0].long()
    tgt = b_directed[:, 1].long()

    labels = _connected_labels(torch.stack([src, tgt], 1), V)
    # labels[src] == labels[tgt], so labels[src] is the edge's component
    edge_component = labels[src]
    unique_components, component_idx = torch.unique(edge_component, return_inverse=True)
    L = unique_components.shape[0]
    edge_count = torch.bincount(component_idx, minlength=L)
    edge_len = (verts[src] - verts[tgt]).norm(dim=-1)
    perim = torch.zeros(L, dtype=dtype, device=device)
    perim.scatter_add_(0, component_idx, edge_len)

    # Unique boundary verts per component, via packed (comp,vert) keys.
    pair_keys = torch.cat([
        component_idx.long() * V + src,
        component_idx.long() * V + tgt,
    ])
    pair_keys = torch.unique(pair_keys)
    pair_v = pair_keys % V
    pair_c = pair_keys // V
    vert_count = torch.bincount(pair_c, minlength=L)

    centroids = torch.zeros((L, 3), dtype=dtype, device=device)
    centroids.scatter_add_(0, pair_c[:, None].expand(-1, 3), verts[pair_v])
    centroids = centroids / vert_count.clamp_min(1).to(dtype).unsqueeze(-1)

    # Closed cycle ⇔ every boundary vert has degree 2 ⇔ vert_count == edge_count.
    is_cycle_component = (vert_count == edge_count) & (vert_count > 0)

    # Keep cycles (and chains if fill_chains) under perim/vert limits; centroid-fan
    # only works for small near-planar holes (else centroid lands off-surface → overlap).
    size_ok = (vert_count >= 3) & (vert_count <= max_verts) & (perim < max_perimeter)
    if fill_chains:
        keep_component = size_ok
    else:
        keep_component = is_cycle_component & size_ok
    if not keep_component.any():
        return verts, faces, colors, 0
    # Only centroid-fan components allocate a new vertex (threshold mirrored below).
    use_centroid_per_comp_pre = keep_component & (vert_count > 8)
    centroid_long = use_centroid_per_comp_pre.long()
    centroid_idx_per_comp = V + centroid_long.cumsum(0) - 1

    # vertex-fan (small cycles): boundary vert as apex, on-surface. centroid-fan (large):
    # insert centroid (near-planar only, but avoids skinny tris on big holes).
    CENTROID_FAN_THRESHOLD = 8

    edge_kept = keep_component[component_idx]
    edge_comp = component_idx[edge_kept]
    kept_src = src[edge_kept]
    kept_tgt = tgt[edge_kept]

    use_centroid_per_comp = keep_component & (vert_count > CENTROID_FAN_THRESHOLD)
    use_centroid_per_edge = use_centroid_per_comp[edge_comp]

    fan_pieces = []
    # Centroid-fan branch
    if use_centroid_per_edge.any():
        kept_centroid = centroid_idx_per_comp[edge_comp[use_centroid_per_edge]]
        fan_pieces.append(torch.stack([
            kept_tgt[use_centroid_per_edge],
            kept_src[use_centroid_per_edge],
            kept_centroid,
        ], dim=1).to(faces.dtype))

    # Vertex-fan branch (small cycles)
    use_vertex_fan_per_comp = keep_component & (vert_count <= CENTROID_FAN_THRESHOLD)
    if use_vertex_fan_per_comp.any():
        # Apex = smallest-id boundary vert; fan (apex, src, tgt) skipping apex-incident edges.
        apex_per_comp = labels[unique_components]
        vf_mask = use_vertex_fan_per_comp[edge_comp]
        if vf_mask.any():
            vf_src = kept_src[vf_mask]
            vf_tgt = kept_tgt[vf_mask]
            vf_comp = edge_comp[vf_mask]
            vf_apex = apex_per_comp[vf_comp]
            non_apex = (vf_src != vf_apex) & (vf_tgt != vf_apex)
            fan_pieces.append(torch.stack([
                vf_tgt[non_apex], vf_src[non_apex], vf_apex[non_apex],
            ], dim=1).to(faces.dtype))

    fan_faces = torch.cat(fan_pieces, dim=0) if fan_pieces else torch.empty((0, 3), dtype=faces.dtype, device=device)

    # Close open chains (centroid-fan only; no-op when fill_chains=False).
    if fill_chains:
        vert_degree = torch.zeros(V, dtype=torch.long, device=device)
        vert_degree.scatter_add_(0, src, torch.ones_like(src))
        vert_degree.scatter_add_(0, tgt, torch.ones_like(tgt))
        is_endpoint = (vert_degree[pair_v] == 1) & use_centroid_per_comp_pre[pair_c]
        if is_endpoint.any():
            ep_v = pair_v[is_endpoint]
            ep_c = pair_c[is_endpoint]
            order = torch.argsort(ep_c, stable=True)
            ep_v_sorted = ep_v[order]
            ep_c_sorted = ep_c[order]
            ep_count_per_c = torch.bincount(ep_c_sorted, minlength=L)
            is_chain_comp = ep_count_per_c == 2
            ep_is_chain = is_chain_comp[ep_c_sorted]
            if ep_is_chain.any():
                chain_ep_v = ep_v_sorted[ep_is_chain]
                chain_ep_c = ep_c_sorted[ep_is_chain]
                assert chain_ep_v.numel() % 2 == 0
                chain_ep_v = chain_ep_v.view(-1, 2)
                chain_ep_c = chain_ep_c.view(-1, 2)[:, 0]
                close_centroid = centroid_idx_per_comp[chain_ep_c]
                close_faces = torch.stack(
                    [chain_ep_v[:, 0], chain_ep_v[:, 1], close_centroid], dim=1
                ).to(faces.dtype)
                fan_faces = torch.cat([fan_faces, close_faces], dim=0)

    # Only centroid-fan components contribute a new vertex; vertex-fan reuses existing.
    new_centroids_v = centroids[use_centroid_per_comp_pre]
    out_v = torch.cat([verts, new_centroids_v], dim=0)
    out_f = torch.cat([faces, fan_faces], dim=0)

    out_c = colors
    if colors is not None:
        c_sum = torch.zeros((L, colors.shape[1]), dtype=colors.dtype, device=device)
        c_sum.scatter_add_(
            0, pair_c[:, None].expand(-1, colors.shape[1]), colors[pair_v])
        c_avg = c_sum / vert_count.clamp_min(1).to(colors.dtype).unsqueeze(-1)
        out_c = torch.cat([colors, c_avg[use_centroid_per_comp_pre]], dim=0)

    return out_v, out_f, out_c, int(keep_component.sum().item())


def weld_vertices_fn(vertices, faces, epsilon=None, epsilon_rel=1e-5, colors=None):
    """Merge coincident vertices via L_inf grid quantization. `epsilon` absolute (None →
    epsilon_rel*bbox_diag); colors averaged per cluster. Returns (v, f, colors, n_welded)."""
    if vertices.ndim == 3:
        v_out, f_out, c_out = [], [], [] if colors is not None else None
        total = 0
        for i in range(vertices.shape[0]):
            ci = colors[i] if colors is not None else None
            v_i, f_i, c_i, n = weld_vertices_fn(vertices[i], faces[i], epsilon, epsilon_rel, ci)
            v_out.append(v_i)
            f_out.append(f_i)
            total += n
            if c_out is not None:
                c_out.append(c_i)
        max_v = max(v.shape[0] for v in v_out)
        for i in range(len(v_out)):
            pad_n = max_v - v_out[i].shape[0]
            if pad_n > 0:
                v_out[i] = torch.cat([v_out[i],
                    torch.zeros(pad_n, 3, device=v_out[i].device, dtype=v_out[i].dtype)], dim=0)
                if c_out is not None:
                    c_out[i] = torch.cat([c_out[i],
                        torch.zeros(pad_n, c_out[i].shape[1], device=c_out[i].device, dtype=c_out[i].dtype)], dim=0)
        c_stack = torch.stack(c_out) if c_out is not None else None
        return torch.stack(v_out), torch.stack(f_out), c_stack, total

    if vertices.shape[0] == 0:
        return vertices, faces, colors, 0
    device = vertices.device
    if epsilon is None:
        bbox = vertices.max(dim=0)[0] - vertices.min(dim=0)[0]
        eps = torch.norm(bbox) * float(epsilon_rel)
        eps = max(float(eps.item()), 1e-12)
    else:
        eps = float(epsilon)
        if eps <= 0:
            return vertices, faces, colors, 0

    scale = 1.0 / eps
    bbox_min = vertices.min(dim=0)[0]
    q = ((vertices - bbox_min) * scale).round().to(torch.int64)
    extent = ((vertices.max(dim=0)[0] - bbox_min) * scale).round().to(torch.int64) + 2
    key = (q[:, 0] * extent[1] + q[:, 1]) * extent[2] + q[:, 2]
    unique_key, inv = torch.unique(key, return_inverse=True)
    n_unique = unique_key.shape[0]
    if n_unique == vertices.shape[0]:
        return vertices, faces, colors, 0

    counts = torch.zeros(n_unique, dtype=vertices.dtype, device=device)
    counts.scatter_add_(0, inv, torch.ones(vertices.shape[0], dtype=vertices.dtype, device=device))
    counts_div = counts.unsqueeze(-1).clamp_min(1.0)

    new_verts = torch.zeros((n_unique, 3), dtype=vertices.dtype, device=device)
    new_verts.scatter_add_(0, inv.unsqueeze(-1).expand_as(vertices), vertices)
    new_verts = new_verts / counts_div

    new_colors = None
    if colors is not None:
        new_colors = torch.zeros((n_unique, colors.shape[1]), dtype=colors.dtype, device=device)
        new_colors.scatter_add_(0, inv.unsqueeze(-1).expand_as(colors), colors)
        new_colors = new_colors / counts_div.to(colors.dtype)

    new_faces = inv[faces.long()].to(faces.dtype) if faces.numel() > 0 else faces
    return new_verts, new_faces, new_colors, int(vertices.shape[0] - n_unique)


def fill_holes_v2_fn(vertices, faces, max_perimeter=0.03, colors=None, weld_epsilon_rel=1e-5, fill_chains=False, max_verts=16):
    """Batched v2 GPU hole-filler. Pre-welds verts first as boundary detection needs shared edges"""
    if vertices.ndim == 3:
        v_list, f_list, c_list = [], [], [] if colors is not None else None
        pbar = comfy.utils.ProgressBar(vertices.shape[0])
        for i in range(vertices.shape[0]):
            ci = colors[i] if colors is not None else None
            v_i, f_i, c_i = fill_holes_v2_fn(vertices[i], faces[i], max_perimeter, ci, weld_epsilon_rel, fill_chains, max_verts)
            v_list.append(v_i)
            f_list.append(f_i)
            if c_list is not None:
                c_list.append(c_i)
            pbar.update(1)
        max_v = max(v.shape[0] for v in v_list)
        for i in range(len(v_list)):
            pad_n = max_v - v_list[i].shape[0]
            if pad_n > 0:
                v_list[i] = torch.cat([v_list[i],
                    torch.zeros(pad_n, 3, device=v_list[i].device, dtype=v_list[i].dtype)], dim=0)
                if c_list is not None:
                    c_list[i] = torch.cat([c_list[i],
                        torch.zeros(pad_n, c_list[i].shape[1], device=c_list[i].device, dtype=c_list[i].dtype)], dim=0)
        c_out = torch.stack(c_list) if c_list is not None else None
        return torch.stack(v_list), torch.stack(f_list), c_out

    if faces.numel() == 0:
        return vertices, faces, colors
    # Adaptive weld: welded surfaces have V/F ≈ 0.5-1.0; V/F > 1 means unwelded (hole-fill
    # would emit a bogus tri per face). Double epsilon until V/F < WELDED_THRESHOLD or WELD_CAP.
    if weld_epsilon_rel > 0:
        eps = float(weld_epsilon_rel)
        WELD_CAP = 1e-2          # ≈ 10 voxels at 1024-res
        WELDED_THRESHOLD = 1.0   # V/F below this is welded enough
        total_welded = 0
        n_escalations = 0
        while True:
            vertices, faces, colors, n = weld_vertices_fn(
                vertices, faces, epsilon=None, epsilon_rel=eps, colors=colors,
            )
            total_welded += n
            ratio = vertices.shape[0] / max(faces.shape[0], 1)
            if ratio < WELDED_THRESHOLD or eps >= WELD_CAP:
                break
            eps = min(eps * 2.0, WELD_CAP)
            n_escalations += 1
        if total_welded > 0 or n_escalations > 0:
            tag = f" (escalated weld epsilon_rel→{eps:.1e} after {n_escalations} step{'s' if n_escalations != 1 else ''})" if n_escalations > 0 else ""
            logging.info(f"[FillHoles] pre-welded {total_welded} verts, V/F={ratio:.2f}{tag}")
        if ratio >= WELDED_THRESHOLD:
            logging.warning(
                f"[FillHoles] even at weld epsilon_rel={WELD_CAP} the mesh stays "
                f"unwelded (V/F={ratio:.2f}, want < {WELDED_THRESHOLD}). Source mesh has "
                f"duplicate verts at distances >{WELD_CAP}× bbox; fix upstream "
                f"(decimate node settings) or run WeldVertices manually with a larger epsilon."
            )
    dev = comfy.model_management.get_torch_device()
    out_v, out_f, out_c, _ = _fill_holes_v2_gpu(
        vertices.to(dev), faces.to(dev), max_perimeter,
        colors.to(dev) if colors is not None else None, fill_chains, max_verts)
    return out_v, out_f, out_c


def _process_mesh_batch(mesh, per_item_fn):
    """Dispatch list/batched/single mesh, extract colors, stack results."""
    mesh = copy.copy(mesh)
    mesh.face_material_ids = None
    mesh.material_slots = None

    def process_single(v, f, c, bar):
        v, f, c = per_item_fn(v, f, c)
        bar.update(1)
        return v, f, c

    is_list = isinstance(mesh.vertices, list)
    is_batched_tensor = not is_list and mesh.vertices.ndim == 3

    if is_list or is_batched_tensor:
        out_v, out_f, out_c = [], [], []
        bsz = len(mesh.vertices) if is_list else mesh.vertices.shape[0]
        bar = comfy.utils.ProgressBar(bsz)

        for i in range(bsz):
            if is_batched_tensor:
                v_i, f_i, c_i, _, _ = get_mesh_batch_item(mesh, i)
            else:
                v_i = mesh.vertices[i]
                f_i = mesh.faces[i]
                c_i = None
                if mesh.vertex_colors is not None:
                    c_i = mesh.vertex_colors[i] if isinstance(mesh.vertex_colors, list) else mesh.vertex_colors

            v_i, f_i, c_i = process_single(v_i, f_i, c_i, bar)

            out_v.append(v_i)
            out_f.append(f_i)
            if c_i is not None:
                out_c.append(c_i)

        if is_batched_tensor:
            packed = pack_variable_mesh_batch(out_v, out_f, out_c if len(out_c) == bsz else None)
            mesh.vertices = packed.vertices
            mesh.faces = packed.faces
            mesh.vertex_colors = packed.vertex_colors
            mesh.vertex_counts = packed.vertex_counts
            mesh.face_counts = packed.face_counts
            mesh.uvs = None
            mesh.normals = None
            mesh.tangents = None
        elif all(v.shape == out_v[0].shape for v in out_v) and all(f.shape == out_f[0].shape for f in out_f):
            mesh.vertices = torch.stack(out_v)
            mesh.faces = torch.stack(out_f)
            if out_c:
                mesh.vertex_colors = torch.stack(out_c)
        else:
            mesh.vertices = out_v
            mesh.faces = out_f
            if out_c:
                mesh.vertex_colors = out_c
    else:
        c = mesh.vertex_colors if hasattr(mesh, 'vertex_colors') and mesh.vertex_colors is not None else None
        bar = comfy.utils.ProgressBar(1)
        v, f, c = process_single(mesh.vertices, mesh.faces, c, bar)
        mesh.vertices = v
        mesh.faces = f
        if c is not None:
            mesh.vertex_colors = c

    return IO.NodeOutput(mesh)


def _fmt_count(n) -> str:
    """Compact integer for status lines, e.g. 853, 12.3K, 1.23M."""
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}".rstrip("0").rstrip(".") + "M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}".rstrip("0").rstrip(".") + "K"
    return str(n)


def _fmt_face_change(n_in, n_out) -> str:
    """'faces: 1.23M → 200K  (-84%)' — the count delta for decimate/remesh status."""
    n_in, n_out = int(n_in), int(n_out)
    pct = f"  ({(n_out - n_in) / n_in * 100:+.0f}%)" if n_in else ""
    return f"faces: {_fmt_count(n_in)} → {_fmt_count(n_out)}{pct}"


class DecimateMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        # qem sub-widgets show only when 'qem' is selected (DynamicCombo).
        placement_options = [
            IO.DynamicCombo.Option(key="midpoint", inputs=[]),
            IO.DynamicCombo.Option(key="qem", inputs=[
                IO.Float.Input("line_quadric_weight", default=0.0, min=0.0, max=100.0, step=0.1,
                               tooltip="Per-edge line-quadric weight; preserves sharp ridges/valleys. 0 = off."),
                IO.Float.Input("feature_edge_quadric_weight", default=0.0, min=0.0, max=1000.0, step=1.0,
                               tooltip="Extra quadric weight on dihedral feature edges (creases). 0 = off."),
                IO.Float.Input("feature_edge_min_dihedral_deg", default=30.0, min=0.0, max=180.0, step=1.0,
                               tooltip="Minimum dihedral angle (degree) to count an edge as a feature edge."),
                IO.Boolean.Input("clamp_v_to_edge", default=True,
                                 tooltip="Project the QEM-optimal position onto the collapsed edge segment."),
            ]),
        ]
        return IO.Schema(
            node_id="DecimateMesh",
            display_name="Decimate Mesh",
            category="3d/mesh",
            description=(
                "Simplifies a mesh to a target face count using QEM, on the active compute "
                "device. 'midpoint' is the cumesh-faithful preset (best quality, preserves thin "
                "features / hair); 'qem' places vertices at the QEM optimum with line/feature-edge "
                "controls. Output stays welded."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Int.Input("target_face_count", default=200_000, min=0, max=50_000_000,
                             tooltip="Target max faces. 0 disables."),
                IO.DynamicCombo.Input("placement_mode", options=placement_options,
                                      display_name="placement_mode",
                                      tooltip="midpoint: cumesh-faithful (recommended). qem: QEM-optimal placement."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, mesh, target_face_count, placement_mode):
        mode = placement_mode.get("placement_mode", "midpoint")
        if mode == "qem":
            # QEM-optimum placement; rest inherit defaults.
            cfg = QEMConfig(
                placement_mode="qem",
                line_quadric_weight=float(placement_mode.get("line_quadric_weight", 0.0)),
                feature_edge_quadric_weight=float(placement_mode.get("feature_edge_quadric_weight", 0.0)),
                feature_edge_min_dihedral_deg=float(placement_mode.get("feature_edge_min_dihedral_deg", 30.0)),
                clamp_v_to_edge=bool(placement_mode.get("clamp_v_to_edge", True)),
            )
        else:
            cfg = QEMConfig()  # midpoint defaults

        # ComfyUI passes meshes on CPU (QEM much slower there); compute on device, return on original.
        compute_device = comfy.model_management.get_torch_device()

        counts = {"in": 0, "out": 0}

        def _fn(v, f, c):
            counts["in"] += int(f.shape[0])
            if target_face_count > 0 and f.shape[0] > target_face_count:
                src_device = v.device
                rv, rf, rc = qem_simplify(
                    v.to(compute_device), f.to(compute_device), int(target_face_count),
                    colors=(c.to(compute_device) if c is not None else None),
                    config=cfg)
                v = rv.to(src_device)
                f = rf.to(src_device)
                if rc is not None:
                    c = rc.to(src_device)
            counts["out"] += int(f.shape[0])
            return v, f, c

        result = _process_mesh_batch(mesh, _fn)

        # Display the face reduction on the node
        if cls.hidden.unique_id:
            PromptServer.instance.send_progress_text(
                _fmt_face_change(counts["in"], counts["out"]), cls.hidden.unique_id)

        return result


class RemeshMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        # sub-widgets show per sign_mode (DynamicCombo).
        sign_mode_options = [
            IO.DynamicCombo.Option(key="udf", inputs=[
                IO.Boolean.Input("qef", default=False, advanced=True,
                                 tooltip="QEF (Quadratic Error Function) vertex placement: sharp edges on hard-surface input, "
                                         "jagged creases on organic input."),
                IO.Boolean.Input("drop_inverted_components", default=False, advanced=True,
                                 tooltip="Drop inward-normal (negative-volume) closed components — the UDF inner shell."),
                IO.Boolean.Input("drop_enclosed_components", default=False, advanced=True,
                                 tooltip="Drop components inside the largest's bbox that fail a point-in-mesh raycast. Disable for legitimate nested parts."),
            ]),
            IO.DynamicCombo.Option(key="sdf", inputs=[
                IO.Boolean.Input("qef", default=True,
                                 tooltip="QEF (Quadratic Error Function) dual-vertex placement (recovers sharp features) vs edge-crossing centroid."),
                IO.Boolean.Input("manifold", default=False,
                                 tooltip="Manifold Dual Contouring: 1-4 dual verts/voxel for multi-sheet cases. Slower."),
            ]),
            IO.DynamicCombo.Option(key="solid", inputs=[
                IO.Float.Input("fill", default=20.0, min=0.0, max=1000.0, step=1.0,
                               tooltip="Cost of closing an opening relative to following the surface. Lower closes "
                                       "larger openings (0 puts a lid on a cup); higher only closes small holes and cracks."),
                IO.Boolean.Input("qef", default=False, advanced=True,
                                 tooltip="QEF (Quadratic Error Function) vertex placement: sharp edges on hard-surface input, "
                                         "jagged creases on organic input."),
            ]),
        ]
        return IO.Schema(
            node_id="RemeshMesh",
            display_name="Remesh Mesh (Narrow-Band DC)",
            category="3d/mesh",
            description=(
                "Re-extracts a uniformly tessellated mesh via a narrow-band distance field + Dual "
                "Contouring, on the active compute device. Normalizes messy / non-manifold / "
                "self-intersecting topology; run before Decimate Mesh to hit an exact face count. "
                "Output stays welded. Meshes reaching past 0.51 or spanning under 0.5 are fitted to the "
                "[-0.5,0.5] cube first and mapped back."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Int.Input("resolution", default=512, min=32, max=2048,
                             tooltip="Voxel grid resolution (output density). 256 ~ 100k faces, 512 ~ 1M. "
                                     "For an exact face count, follow with Decimate Mesh."),
                IO.DynamicCombo.Input("sign_mode", options=sign_mode_options, display_name="sign_mode",
                                      tooltip="udf: robust to messy/non-manifold input. sdf: clean single "
                                              "surface with QEF (Quadratic Error Function) sharp-feature recovery, but needs consistent winding. "
                                              "solid: one watertight solid from messy input: a global inside/outside graph cut "
                                              "(CelloCut) removes double shells and closes small holes. Slower."),
                IO.Float.Input("band", default=1.0, min=0.5, max=4.0, step=0.1, advanced=True,
                               tooltip="Narrow-band width in voxel units. In udf mode also offsets the surface; in solid mode it is the "
                                       "closing radius: creases are filleted and gaps bridged at this size, the surface sits half a voxel out."),
                IO.Float.Input("project_back", default=0.0, min=0.0, max=1.0, step=0.05, advanced=True,
                               tooltip="Linearly interpolate vertices toward the original surface (0 = pure DC, 1 = snapped)."),
                IO.Boolean.Input("fix_poles", default=False, advanced=True,
                                 tooltip="Collapse valence-3 vertex pairs (DC T-junction artifact)."),
                IO.Int.Input("smooth_iters", default=0, min=0, max=20,
                             tooltip="Taubin smoothing iterations (0 = off). 2-3 cleans DC staircase-like artifacts; higher over-smooth QEF edges."),
                IO.Float.Input("drop_small_components", default=0.01, min=0.0, max=0.5, step=0.005, advanced=True,
                               tooltip="Drop components below this fraction of the largest's face count. 0 disables."),
                IO.Int.Input("precluster_max_verts", default=20_000_000, min=0, max=100_000_000, advanced=True,
                             tooltip="Cap input vertex count before the field queries, inputs above this are cluster-decimated to it first. Prevents OOM on huge meshes."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, mesh, resolution, sign_mode, band,
                project_back, fix_poles, smooth_iters,
                drop_small_components, precluster_max_verts):
        mode = sign_mode.get("sign_mode", "udf")
        # mode-specific sub-widgets (absent → defaults)
        qef = bool(sign_mode.get("qef", mode == "sdf"))
        manifold = bool(sign_mode.get("manifold", False))
        drop_inverted_components = bool(sign_mode.get("drop_inverted_components", False))
        drop_enclosed_components = bool(sign_mode.get("drop_enclosed_components", False))
        fill = float(sign_mode.get("fill", 20.0))

        # ComfyUI passes meshes on CPU (remesh far faster on GPU); compute on device, return on original.
        compute_device = comfy.model_management.get_torch_device()
        memory_required = max(resolution ** 3 * 64, _mesh_face_count(mesh) * 512)
        _prepare_gpu_mesh_processing(compute_device, memory_required)
        counts = {"in": 0, "out": 0}

        def _fn(v, f, c):
            counts["in"] += int(f.shape[0])
            src_device = v.device
            vv = v.to(compute_device).float()
            ff = f.to(compute_device).to(torch.int64)
            cc = c.to(compute_device).float() if c is not None else None

            # a NaN, inf or float-limit vertex would poison every bound and distance: its faces go, and then every vertex
            # no face uses, so neither it nor a stray can move the precluster grid or the fit below
            bad = ~(vv.abs() < 1e38).all(dim=1)
            if bad.any():
                ff = ff[~bad[ff].any(dim=1)]
            used = torch.zeros(vv.shape[0], dtype=torch.bool, device=compute_device)
            used[ff.reshape(-1)] = True
            vv, ff, cc = vv[used], (used.cumsum(0) - 1)[ff], cc[used] if cc is not None else None

            # cluster-decimate very large inputs before field queries
            if precluster_max_verts > 0 and vv.shape[0] > precluster_max_verts:
                vv, ff, cc = qem_cluster_decimate(
                    vv, ff, target_verts=int(precluster_max_verts), colors=cc)

            if ff.numel() == 0:  # none to begin with, none finite, or the precluster collapsed them all
                return vv[:0].to(src_device), ff[:0].to(device=src_device, dtype=torch.int32), cc[:0].to(src_device) if cc is not None else None

            # Fixed [-0.5,0.5] cube domain (matches cumesh/TRELLIS2); scale ≈ 1.0 any resolution.
            rs_scale = (resolution + 3.0 * band) / resolution
            rs_center = torch.zeros(3, dtype=vv.dtype, device=compute_device)

            # Generated meshes fill that cube, spilling to ~0.505, and stay as they are; anything else is fitted into it and mapped back
            lo, hi = vv.min(dim=0)[0], vv.max(dim=0)[0]
            extent = float((hi - lo).max())
            reach = float(torch.max(-lo, hi).max())
            fit = extent > 0 and (reach > 0.51 or extent < 0.5)
            if fit:
                mesh_center = 0.5 * (lo + hi)
                cell = rs_scale / resolution
                margin = math.ceil(band) + 1  # cells past the extremes: the band shell and a corner beyond it
                span = (resolution - 2 * margin) * cell
                vv = (vv - mesh_center) / extent * span
                # the centre and the extremes land a quarter cell past a corner plane: a flat mesh or box face on a plane has no
                # crossings in udf and sdf, and mid-cell its symmetric shell leaves the solid cut empty
                rs_center = rs_center + ((resolution / 2 - 0.25) % 1) * cell

            rv, rf, rc = remesh_narrow_band_dc(
                vv, ff,
                resolution=int(resolution),
                band=float(band), project_back=float(project_back),
                qef=qef, sign_mode=mode,
                manifold=manifold, fill=fill, fix_poles=bool(fix_poles),
                smooth_iters=int(smooth_iters),
                drop_small_components=float(drop_small_components),
                drop_inverted_components=drop_inverted_components,
                drop_enclosed_components=drop_enclosed_components,
                scale=rs_scale, center=rs_center, colors=cc)

            if fit:
                rv = rv / span * extent + mesh_center
            v = rv.to(src_device)
            f = rf.to(device=src_device, dtype=torch.int32)
            c = rc.to(src_device) if rc is not None else None
            counts["out"] += int(f.shape[0])
            return v, f, c

        result = _process_mesh_batch(mesh, _fn)

        # Display the face change on the node
        if cls.hidden.unique_id:
            PromptServer.instance.send_progress_text(
                _fmt_face_change(counts["in"], counts["out"]), cls.hidden.unique_id)

        return result


def _pack_uv_meshes(vs, fs, uvs, colors):
    """Pack per-item (verts, faces, uvs[, colors]) into a MESH; stack if single, else pad."""
    if len(vs) == 1:
        m = Types.MESH(vertices=vs[0].unsqueeze(0), faces=fs[0].unsqueeze(0), uvs=uvs[0].unsqueeze(0))
        if colors is not None:
            m.vertex_colors = colors[0].unsqueeze(0)
        return m
    bsz = len(vs)
    dev = vs[0].device
    maxv = max(v.shape[0] for v in vs)
    maxf = max(f.shape[0] for f in fs)
    pv = vs[0].new_zeros((bsz, maxv, 3))
    pf = fs[0].new_zeros((bsz, maxf, 3))
    pu = uvs[0].new_zeros((bsz, maxv, 2))
    for i, (v, f, u) in enumerate(zip(vs, fs, uvs)):
        pv[i, :v.shape[0]] = v
        pf[i, :f.shape[0]] = f
        pu[i, :u.shape[0]] = u
    vc = torch.tensor([v.shape[0] for v in vs], device=dev, dtype=torch.int64)
    fc = torch.tensor([f.shape[0] for f in fs], device=dev, dtype=torch.int64)
    m = Types.MESH(vertices=pv, faces=pf, uvs=pu, vertex_counts=vc, face_counts=fc)
    if colors is not None:
        pc = colors[0].new_zeros((bsz, maxv, colors[0].shape[1]))
        for i, c in enumerate(colors):
            pc[i, :c.shape[0]] = c
        m.vertex_colors = pc
    return m


def _uv_weld_vertices(v, f, weld_distance):
    """Merge coincident verts; returns (welded_v, welded_f, welded_to_orig); last None if no welding."""
    v_np = v.cpu().numpy()
    f_np = f.cpu().numpy()
    if v_np.size == 0:
        return v, f, None
    extent = float(np.linalg.norm(v_np.max(axis=0) - v_np.min(axis=0)))
    tol = weld_distance if weld_distance > 0.0 else 1e-5 * extent
    if tol <= 0.0:
        return v, f, None
    keys = np.round(v_np / tol).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    n_unique = int(inv.max()) + 1
    if n_unique >= v_np.shape[0]:
        return v, f, None
    v_welded = np.zeros((n_unique, 3), dtype=np.float32)
    counts = np.zeros(n_unique, dtype=np.int64)
    np.add.at(v_welded, inv, v_np)
    np.add.at(counts, inv, 1)
    v_welded /= counts[:, None]
    welded_to_orig = np.empty(n_unique, dtype=np.int64)
    welded_to_orig[inv] = np.arange(v_np.shape[0], dtype=np.int64)
    v_new = torch.from_numpy(v_welded).to(v.dtype).to(v.device)
    f_new = torch.from_numpy(inv[f_np]).to(f.dtype).to(f.device)
    return v_new, f_new, welded_to_orig


def _uv_unwrap(positions, indices, segmenter, resolution, padding, weld_distance):
    """UV-unwrap a single mesh; returns (vmapping, indices, uvs); vmapping maps each output
    vertex to an input vertex (seam verts duplicated)."""
    t_start = time.perf_counter()
    # phase-weighted node progress: weld/mesh 2%, segment 33%, extract 5%, param 25%, pack 33%
    pbar = comfy.utils.ProgressBar(1000)
    v_in = positions.to(torch.float32)
    f_in = indices.to(torch.long).reshape(-1, 3)
    v_in, f_in, welded_to_orig = _uv_weld_vertices(v_in, f_in, weld_distance)

    # drop degenerate faces (repeated index; corrupt edge adjacency)
    degen = ((f_in[:, 0] == f_in[:, 1]) | (f_in[:, 1] == f_in[:, 2]) | (f_in[:, 2] == f_in[:, 0]))
    if bool(degen.any()):
        f_in = f_in[~degen]

    mesh = _uv_mesh.build_mesh(v_in, f_in)
    ff = mesh.face_face
    if ff.numel() and float((ff >= 0).float().mean().item()) < 0.25:
        logging.warning("[uv_unwrap] mesh face-adjacency < 25% — vertices appear un-welded "
                        "(triangle soup); UV charts will be per-face. Raise weld_distance.")

    pbar.update_absolute(20, 1000)
    def _seg_progress(done, total):
        pbar.update_absolute(20 + (330 * done) // max(total, 1), 1000)
    if segmenter == "pec":
        face_chart = _uv_seg.cluster_charts_pec(mesh, max_cost=1.0, progress_callback=_seg_progress)
    elif segmenter == "adaptive":
        face_chart = _uv_seg.segment_charts(mesh, max_cost=2.0, progress_callback=_seg_progress)
    else:
        raise ValueError(f"unknown segmenter '{segmenter}'. valid: pec, adaptive")
    pbar.update_absolute(350, 1000)

    n_charts = int(face_chart.max().item()) + 1 if face_chart.numel() else 0
    areas_cpu = _uv_mesh.chart_3d_areas(mesh.face_area, face_chart, n_charts).detach().cpu()

    if n_charts == 0:
        return (np.empty(0, dtype=np.int64), np.zeros((0, 3), dtype=np.int64),
                np.empty((0, 2), dtype=np.float32))

    # vectorized chart extraction: one global sort/unique replaces per-chart unique/searchsorted
    face_chart_np = face_chart.cpu().numpy()
    faces_np = mesh.faces.cpu().numpy()
    vertices_np = mesh.vertices.cpu().numpy()
    face_face_np = mesh.face_face.cpu().numpy()
    order = np.argsort(face_chart_np, kind="stable")
    chart_counts_np = np.bincount(face_chart_np, minlength=n_charts)
    chart_offsets_np = np.zeros(n_charts + 1, dtype=np.int64)
    np.cumsum(chart_counts_np, out=chart_offsets_np[1:])
    faces_sorted = faces_np[order]
    chart_sorted = face_chart_np[order]
    n_verts_in = max(vertices_np.shape[0], 1)
    chart_of_slot = np.repeat(chart_sorted, 3)
    uniq_keys, local_flat = np.unique(chart_of_slot * n_verts_in + faces_sorted.reshape(-1),
                                      return_inverse=True)
    used_verts_all = uniq_keys % n_verts_in          # per-chart sorted unique verts, concatenated
    vert_counts = np.bincount(uniq_keys // n_verts_in, minlength=n_charts)
    vert_offsets = np.zeros(n_charts + 1, dtype=np.int64)
    np.cumsum(vert_counts, out=vert_offsets[1:])
    local_faces_all = (local_flat - vert_offsets[chart_of_slot]).reshape(-1, 3)
    pos_in_chart = np.empty(order.size, dtype=np.int64)
    pos_in_chart[order] = np.arange(order.size) - chart_offsets_np[chart_sorted]
    ff_sorted = face_face_np[order]
    ff_safe = np.maximum(ff_sorted, 0)
    keep = (ff_sorted >= 0) & (face_chart_np[ff_safe] == chart_sorted[:, None])
    local_ff_all = np.where(keep, pos_in_chart[ff_safe], -1)

    pbar.update_absolute(400, 1000)

    # parameterize (batched): ortho-project every chart at once, batched stretch metrics
    # decide acceptance, rejected charts solve ABF/LSCM in dense per-size-bucket batches
    chart_of_vert = (uniq_keys // n_verts_in).astype(np.int64)
    verts_concat = vertices_np[used_verts_all].astype(np.float64)
    gl_faces = local_faces_all + vert_offsets[chart_sorted][:, None]
    face_pos = pos_in_chart[order]                       # row of each (sorted) face in its chart
    uv0 = _uv_param.ortho_project_concat(verts_concat, chart_of_vert, n_charts)
    rms, mx, n_flip, n_zero = _uv_param.stretch_metrics_concat(
        verts_concat, uv0, gl_faces, chart_sorted, n_charts)
    valid_chart = (vert_counts >= 3) & (chart_counts_np > 0)
    auto = valid_chart & (chart_counts_np <= 5)          # tiny charts always keep ortho
    flip_ok = (n_flip == 0) | (n_flip == chart_counts_np)
    cand = valid_chart & ~auto & flip_ok & (n_zero == 0) & (rms <= 1.5) & (mx <= 2.0)
    param_done = int(auto.sum())
    pbar.update_absolute(400 + (250 * param_done) // n_charts, 1000)

    ortho_ok = auto.copy()
    cand_ids = np.nonzero(cand)[0]
    for c in tqdm(cand_ids, desc="unwrap: ortho checks", unit="chart", leave=False):
        f0, f1 = chart_offsets_np[c], chart_offsets_np[c + 1]
        v0, v1 = vert_offsets[c], vert_offsets[c + 1]
        if not _uv_param._uv_boundary_self_intersects(
                uv0[v0:v1], local_faces_all[f0:f1], local_ff_all[f0:f1]):
            ortho_ok[c] = True
        param_done += 1
        pbar.update_absolute(400 + (250 * param_done) // n_charts, 1000)

    lscm_mask = valid_chart & ~ortho_ok
    batchable = vert_counts <= _uv_param.LSCM_BATCH_MAX_VERTS
    lscm_ids = np.nonzero(lscm_mask & batchable)[0]
    big_ids = np.nonzero(lscm_mask & ~batchable)[0]
    lscm_uv = _uv_param.lscm_charts_batch(
        verts_concat, uv0, gl_faces, face_pos, chart_sorted, chart_of_vert,
        vert_offsets, lscm_ids, n_charts,
        device=comfy.model_management.get_torch_device())
    param_done += int(lscm_ids.size)
    pbar.update_absolute(400 + (250 * param_done) // n_charts, 1000)

    uvs_np_list: list = [None] * n_charts
    uv0_f32 = uv0.astype(np.float32)
    for c in tqdm(big_ids, desc="unwrap: LSCM (large charts)", unit="chart", leave=False):
        f0, f1 = chart_offsets_np[c], chart_offsets_np[c + 1]
        v0, v1 = vert_offsets[c], vert_offsets[c + 1]
        uvs_t = _uv_param.lscm_chart(
            torch.from_numpy(verts_concat[v0:v1]),
            torch.from_numpy(local_faces_all[f0:f1]),
            torch.from_numpy(local_ff_all[f0:f1]), pin_positions=uv0[v0:v1])
        lscm_uv[int(c)] = uvs_t.detach().cpu().numpy().astype(np.float32)
        param_done += 1
        pbar.update_absolute(400 + (250 * param_done) // n_charts, 1000)
    for c in range(n_charts):
        v0, v1 = vert_offsets[c], vert_offsets[c + 1]
        if ortho_ok[c]:
            uvs_np_list[c] = uv0_f32[v0:v1]
            continue
        u = lscm_uv.get(int(c))
        if u is not None and np.all(np.isfinite(u)) and u.size:
            # collapsed UV island (aspect > 100:1) blows up packing scale; keep ortho instead
            bbox = u.max(axis=0) - u.min(axis=0)
            if max(float(bbox.max()), 1e-12) / max(float(bbox.min()), 1e-12) <= 100.0:
                uvs_np_list[c] = u
                continue
        uvs_np_list[c] = (uv0_f32[v0:v1] if valid_chart[c]
                          else np.zeros((v1 - v0, 2), dtype=np.float32))

    # per-chart UV areas in one pass over all faces
    uvs_all_np = np.concatenate(uvs_np_list)
    ua, ub, uc = uvs_all_np[gl_faces[:, 0]], uvs_all_np[gl_faces[:, 1]], uvs_all_np[gl_faces[:, 2]]
    tri_uv_area = 0.5 * np.abs(
        (ub[:, 0] - ua[:, 0]) * (uc[:, 1] - ua[:, 1])
        - (uc[:, 0] - ua[:, 0]) * (ub[:, 1] - ua[:, 1]))
    uv_area_np = np.bincount(chart_sorted, weights=tri_uv_area.astype(np.float64),
                             minlength=n_charts)

    areas_3d_np = areas_cpu.numpy().astype(np.float64)

    # auto-tune texel density toward `resolution` (~0.62 pack fill)
    total_3d_area = float(areas_3d_np.sum()) or 1.0
    target_dim = float(resolution) if resolution > 0 else 1024.0
    tex_per_unit = math.sqrt((target_dim * target_dim) * 0.62 / total_3d_area)

    with tqdm(total=2 * n_charts, desc="unwrap: pack", unit="chart", leave=False) as tq_pack:
        def _pack_progress(done, total):
            tq_pack.update(done - tq_pack.n)
            pbar.update_absolute(650 + (340 * done) // max(total, 1), 1000)
        p_x, p_y, p_sw, p_th, p_sc, p_chh, atlas_w, atlas_h = _uv_pack.pack_bitmap_concat(
            uvs_all_np, vert_offsets, local_faces_all, chart_offsets_np,
            areas_3d_np, uv_area_np,
            texels_per_unit=tex_per_unit, padding_texels=padding,
            progress_callback=_pack_progress)
    pbar.update_absolute(1000, 1000)

    # assembly: output verts are the per-chart used-vert lists concatenated in chart order,
    # so vert_offsets doubles as the output vertex cursor
    n_in_faces = mesh.faces.shape[0]
    out_indices = np.zeros((n_in_faces, 3), dtype=np.int64)
    out_indices[order] = gl_faces
    vmapping_out = used_verts_all if welded_to_orig is None else welded_to_orig[used_verts_all]
    uvs_out = _uv_pack.apply_placements_concat(
        uvs_all_np, vert_offsets, p_x, p_y, p_sw, p_th, p_sc, p_chh, atlas_w, atlas_h)
    logging.info(f"[uv_unwrap] {mesh.faces.shape[0]} faces -> {n_charts} charts, "
                 f"atlas {atlas_w}x{atlas_h}, {time.perf_counter() - t_start:.1f}s")
    return vmapping_out, out_indices, uvs_out


class UnwrapMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="UnwrapMesh",
            display_name="Unwrap Mesh UVs",
            category="3d/texturing",
            description=(
                "Generates a UV atlas: segments the surface into charts, parameterizes each, packs into a [0,1] atlas. "
                "Vertices on chart seams are duplicated (one copy per chart, same position, own UV), so the output mesh "
                "has more vertices than the input. Run after Remesh/Decimate, before texture baking."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Combo.Input("segmenter", options=["pec", "adaptive"], default="pec",
                               tooltip="pec: fast parallel-edge-collapse charting on GPU. adaptive: CPU, slower."),
                IO.Int.Input("resolution", default=1024, min=0, max=8192, step=256,
                             tooltip="Target atlas resolution for texel-density auto-scale (0 = fit-to-content)."),
                IO.Int.Input("padding", default=1, min=0, max=16,
                             tooltip="Texel padding between charts."),
                IO.Float.Input("weld_distance", default=0.0, min=0.0, max=1.0, step=0.0001,
                               tooltip="Coincident-vert merge radius as a fraction of mesh extent (0 = auto). "
                                       "Raise to ~0.001 if you get per-triangle charts (unwelded input)."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
            hidden=[IO.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, mesh, segmenter, resolution, padding, weld_distance):
        compute_device = comfy.model_management.get_torch_device()
        _prepare_gpu_mesh_processing(compute_device, _mesh_face_count(mesh) * 14 * 1024)
        seg_device = compute_device if segmenter == "pec" else torch.device("cpu")

        is_list = isinstance(mesh.vertices, list)
        is_batched = not is_list and mesh.vertices.ndim == 3
        bsz = len(mesh.vertices) if is_list else (mesh.vertices.shape[0] if is_batched else 1)
        bar = comfy.utils.ProgressBar(bsz)

        out_v, out_f, out_uv, out_c = [], [], [], []
        for i in range(bsz):
            if is_list or is_batched:
                vi, fi = mesh.vertices[i], mesh.faces[i]
                ci = None
                vc = mesh.vertex_colors
                if vc is not None:
                    ci = vc[i] if (isinstance(vc, list) or vc.ndim == 3) else vc
            else:
                vi, fi = mesh.vertices, mesh.faces
                ci = mesh.vertex_colors

            src_device = vi.device
            vnp = vi.detach().cpu().numpy().astype(np.float32)
            extent = float(np.linalg.norm(vnp.max(0) - vnp.min(0))) if vnp.shape[0] else 0.0
            weld_abs = weld_distance * extent if weld_distance > 0.0 else 0.0

            vmapping, indices, uvs = _uv_unwrap(
                vi.to(seg_device).float(), fi.to(seg_device).long(),
                segmenter, int(resolution), int(padding), weld_abs)
            uvs = uvs.copy()
            uvs[:, 1] = 1.0 - uvs[:, 1]                       # UV y flipped vs trimesh

            out_v.append(torch.from_numpy(vnp[vmapping]).to(src_device))
            out_f.append(torch.from_numpy(indices).to(device=src_device, dtype=torch.int32))
            out_uv.append(torch.from_numpy(uvs.astype(np.float32)).to(src_device))
            if ci is not None:
                cnp = ci.detach().cpu().numpy()
                out_c.append(torch.from_numpy(np.ascontiguousarray(cnp[vmapping])).to(src_device))
            bar.update(1)

        out_mesh = _pack_uv_meshes(out_v, out_f, out_uv, out_c if out_c else None)
        if mesh.texture is not None:
            out_mesh.texture = mesh.texture

        if cls.hidden.unique_id:
            PromptServer.instance.send_progress_text(
                f"UV: {_fmt_count(out_v[0].shape[0])} verts / {_fmt_count(out_f[0].shape[0])} faces"
                f" · atlas ~{resolution}px",
                cls.hidden.unique_id)
        return IO.NodeOutput(out_mesh)


def _uv_sorted_edge_keys(indices: np.ndarray):
    """Sorted undirected edge keys; returns (sorted_keys, face_id, lo, hi, first_mask)."""
    a = indices.ravel().astype(np.int64)
    b = np.roll(indices, -1, axis=1).ravel().astype(np.int64)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    V = int(indices.max()) + 1
    key = lo * V + hi
    order = np.argsort(key, kind="stable")
    sk = key[order]
    fid = (np.arange(a.size, dtype=np.int64) // 3)[order]
    first = np.ones(sk.size, dtype=bool)
    first[1:] = sk[1:] != sk[:-1]
    return sk, fid, lo[order], hi[order], first


def _uv_faces_to_chart_ids(indices: np.ndarray) -> np.ndarray:
    """Chart = connected component of faces sharing a (non-seam-duplicated) UV vertex."""
    F = indices.shape[0]
    if F == 0:
        return np.empty(0, dtype=np.int64)
    _sk, fid, _lo, _hi, first = _uv_sorted_edge_keys(indices)
    group_id = np.cumsum(first) - 1
    starts = np.nonzero(first)[0]
    rows = fid[starts[group_id[~first]]]
    cols = fid[~first]
    if rows.size == 0:
        return np.arange(F, dtype=np.int64)
    adj = csr_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(F, F))
    _, labels = connected_components(adj, directed=False)
    return labels.astype(np.int64)


_UV_TAB20 = np.array([
    [0.121568627, 0.466666667, 0.705882353], [0.682352941, 0.780392157, 0.909803922],
    [1.000000000, 0.498039216, 0.054901961], [1.000000000, 0.733333333, 0.470588235],
    [0.172549020, 0.627450980, 0.172549020], [0.596078431, 0.874509804, 0.541176471],
    [0.839215686, 0.152941176, 0.156862745], [1.000000000, 0.596078431, 0.588235294],
    [0.580392157, 0.403921569, 0.741176471], [0.772549020, 0.690196078, 0.835294118],
    [0.549019608, 0.337254902, 0.294117647], [0.768627451, 0.611764706, 0.580392157],
    [0.890196078, 0.466666667, 0.760784314], [0.968627451, 0.713725490, 0.823529412],
    [0.498039216, 0.498039216, 0.498039216], [0.780392157, 0.780392157, 0.780392157],
    [0.737254902, 0.741176471, 0.133333333], [0.858823529, 0.858823529, 0.552941176],
    [0.090196078, 0.745098039, 0.811764706], [0.619607843, 0.854901961, 0.898039216],
], dtype=np.float32)


def _uv_palette(n: int) -> np.ndarray:
    rng = np.random.RandomState(42)
    perm = rng.permutation(max(1, n))
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(n):
        out[i] = _UV_TAB20[perm[i % len(perm)] % 20]
    return out


def _uv_render_atlas(uvs_np, indices_np, resolution, device,
                     bg=(0.13, 0.13, 0.13), edge=(0.0, 0.0, 0.0)):
    """Tile-based torch rasterizer of the UV atlas (charts colored, borders outlined); (H,W,3)."""
    w = h = int(resolution)
    chart_ids_np = _uv_faces_to_chart_ids(indices_np)
    uvs = torch.from_numpy(uvs_np).to(device=device, dtype=torch.float32)
    indices = torch.from_numpy(indices_np).to(device=device, dtype=torch.long)
    chart_ids = torch.from_numpy(chart_ids_np).to(device=device, dtype=torch.long)

    img = torch.tensor(bg, dtype=torch.float32, device=device).expand(h, w, 3).contiguous()
    if indices.numel() == 0:
        return img

    n_charts = int(chart_ids.max().item()) + 1 if chart_ids.numel() else 1
    colors = torch.from_numpy(_uv_palette(n_charts)).to(device=device, dtype=torch.float32)

    uv_px = uvs.clone()
    uv_px[:, 0] = uv_px[:, 0].clamp(0.0, 1.0) * (w - 1)
    uv_px[:, 1] = uv_px[:, 1].clamp(0.0, 1.0) * (h - 1)

    tri = uv_px[indices]
    x0 = tri[:, 0, 0]
    y0 = tri[:, 0, 1]
    x1 = tri[:, 1, 0]
    y1 = tri[:, 1, 1]
    x2 = tri[:, 2, 0]
    y2 = tri[:, 2, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    nondegen = denom.abs() > 1e-20

    xmin = torch.minimum(torch.minimum(x0, x1), x2).floor().clamp_(0, w - 1).long()
    xmax = torch.maximum(torch.maximum(x0, x1), x2).ceil().clamp_(0, w - 1).long()
    ymin = torch.minimum(torch.minimum(y0, y1), y2).floor().clamp_(0, h - 1).long()
    ymax = torch.maximum(torch.maximum(y0, y1), y2).ceil().clamp_(0, h - 1).long()

    # full point-in-tri over all pairs is O(H*W*F); tile and test only bbox-overlapping tris
    TILE = 64
    eps = 1e-6
    for ty in range(0, h, TILE):
        ty_end = min(ty + TILE, h)
        for tx in range(0, w, TILE):
            tx_end = min(tx + TILE, w)
            tri_mask = (nondegen & (xmin < tx_end) & (xmax >= tx)
                        & (ymin < ty_end) & (ymax >= ty))
            if not tri_mask.any():
                continue
            idx = torch.nonzero(tri_mask, as_tuple=True)[0]
            ys = torch.arange(ty, ty_end, dtype=torch.float32, device=device) + 0.5
            xs = torch.arange(tx, tx_end, dtype=torch.float32, device=device) + 0.5
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            sub_x0 = x0[idx][:, None, None]
            sub_y0 = y0[idx][:, None, None]
            sub_x1 = x1[idx][:, None, None]
            sub_y1 = y1[idx][:, None, None]
            sub_x2 = x2[idx][:, None, None]
            sub_y2 = y2[idx][:, None, None]
            sub_den = denom[idx][:, None, None]
            bx = ((sub_y1 - sub_y2) * (xx - sub_x2) + (sub_x2 - sub_x1) * (yy - sub_y2)) / sub_den
            by = ((sub_y2 - sub_y0) * (xx - sub_x2) + (sub_x0 - sub_x2) * (yy - sub_y2)) / sub_den
            bz = 1.0 - bx - by
            inside = (bx >= -eps) & (by >= -eps) & (bz >= -eps)
            if not inside.any():
                continue
            hit_any = inside.any(dim=0)
            best_tri = idx[inside.int().argmax(dim=0)]
            tile_color = colors[chart_ids[best_tri]]
            tile_img = img[ty:ty_end, tx:tx_end]
            tile_img[hit_any] = tile_color[hit_any]
            img[ty:ty_end, tx:tx_end] = tile_img

    # chart outlines: UV-space borders are open boundaries (edges with 1 incident face)
    _sk, _fid, lo, hi, first = _uv_sorted_edge_keys(indices_np)
    starts = np.nonzero(first)[0]
    counts = np.diff(np.append(starts, first.size))
    boundary = counts == 1
    uv_cpu = uv_px.cpu().numpy()
    px_xs, px_ys = [], []
    for a, b in zip(lo[starts[boundary]], hi[starts[boundary]]):
        p0 = uv_cpu[a]
        p1 = uv_cpu[b]
        steps = int(max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) + 1)
        if steps <= 1:
            continue
        ts = np.linspace(0.0, 1.0, steps)
        xs = (p0[0] + (p1[0] - p0[0]) * ts).astype(np.int32)
        ys = (p0[1] + (p1[1] - p0[1]) * ts).astype(np.int32)
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        px_xs.append(xs[valid])
        px_ys.append(ys[valid])
    if px_xs:
        xs_all = torch.from_numpy(np.concatenate(px_xs)).to(device=device, dtype=torch.long)
        ys_all = torch.from_numpy(np.concatenate(px_ys)).to(device=device, dtype=torch.long)
        img[ys_all, xs_all] = torch.tensor(edge, dtype=torch.float32, device=device)

    return img


class RenderUVAtlas(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="RenderUVAtlas",
            display_name="Render UV Atlas",
            category="3d/texturing",
            description=("Renders a mesh's UV layout as an image."),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Int.Input("resolution", default=1024, min=64, max=4096, step=64),
            ],
            outputs=[IO.Image.Output("image")],
        )

    @classmethod
    def execute(cls, mesh, resolution):
        uvs_t = mesh.uvs
        if uvs_t is None:
            raise RuntimeError("mesh has no UVs to render. Run UnwrapMesh first.")
        uvs_np = uvs_t.detach().cpu().numpy()
        if uvs_np.ndim == 3:
            uvs_np = uvs_np[0]
        f = mesh.faces
        if torch.is_tensor(f):
            f = f.detach().cpu().numpy()
        if f.ndim == 3:
            f = f[0]
        f = np.ascontiguousarray(f, dtype=np.int64)
        uvs_np = np.ascontiguousarray(uvs_np, dtype=np.float32)
        device = comfy.model_management.get_torch_device()
        img = _uv_render_atlas(uvs_np, f, int(resolution), device)
        return IO.NodeOutput(img.detach().cpu().unsqueeze(0))


class FillHoles(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="FillHoles",
            display_name="Fill Holes",
            category="3d/mesh",
            description=(
                "Fills holes up to a max perimeter, preserving existing geometry/UVs. GPU-vectorised with auto-corrected winding and loop-averaged centroid colors"
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Float.Input("max_perimeter", default=0.03, min=0.0, step=0.0001,
                               tooltip="Max hole perimeter to fill. 0 disables."),
                IO.Float.Input("weld_epsilon_rel", default=1e-5, min=0.0, step=1e-6,
                               tooltip="Pre-weld tolerance (fraction of bounding box diagonal); boundary detection "
                                       "needs welded vertices. 0 skips."),
                IO.Int.Input("max_vertices", default=16, min=3, max=1024,
                             tooltip="Cap boundary vertices per cycle; centroid-fan only works for small "
                                     "near-planar holes. Keep ≤16."),
                IO.Boolean.Input("fill_chains", default=False,
                                 tooltip="Also fill open chains (not just cycles). Noisy; OFF matches cumesh."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, mesh, max_perimeter, weld_epsilon_rel, max_vertices, fill_chains):
        def _fn(v, f, c):
            if max_perimeter > 0:
                v, f, c = fill_holes_v2_fn(
                    v, f, max_perimeter=max_perimeter, colors=c,
                    weld_epsilon_rel=weld_epsilon_rel,
                    fill_chains=fill_chains,
                    max_verts=max_vertices,
                )
            return v, f, c
        return _process_mesh_batch(mesh, _fn)


class WeldVertices(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="WeldVertices",
            display_name="Weld Vertices",
            category="3d/mesh",
            description=(
                "Merge coincident vertices via L_inf grid quantization. Use when a mesh comes in "
                "unwelded (per-face verts, no shared edges) — pre-pass before FillHoles, "
                "DecimateMesh, or any topology-aware op. Colors averaged per cluster."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Float.Input("epsilon_rel", default=1e-5, min=0.0, step=1e-6,
                               tooltip="Weld tolerance (fraction of bbox diagonal). 1e-5 for float dedup; "
                                       "1e-3 for visibly-close-but-distinct verts."),
                IO.Float.Input("epsilon_abs", default=0.0, min=0.0, step=1e-6,
                               tooltip="Absolute weld tolerance (overrides epsilon_rel when > 0)."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, mesh, epsilon_rel, epsilon_abs):
        eps = epsilon_abs if epsilon_abs > 0 else None
        def _fn(v, f, c):
            v, f, c, n = weld_vertices_fn(v, f, epsilon=eps, epsilon_rel=epsilon_rel, colors=c)
            if n > 0:
                logging.info(f"[WeldVertices] merged {n} verts ({v.shape[0]} remain)")
            return v, f, c
        return _process_mesh_batch(mesh, _fn)


class MeshSmoothNormals(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="MeshSmoothNormals",
            display_name="Smooth Mesh Normals",
            category="3d/mesh",
            description=(
                "Compute smooth per-vertex normals and attach them to the mesh. Meshes "
                "without normals are shaded flat (per-face) by glTF viewers; this makes "
                "them shade smoothly. With crease_angle below 180, edges sharper than the "
                "threshold are kept hard by splitting vertices along them."
            ),
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Float.Input("crease_angle", default=180.0, min=0.0, max=180.0, step=1.0,
                               tooltip="Edges whose dihedral angle exceeds this value (degrees) stay "
                                       "hard (vertices are split). 180 = fully smooth; lower "
                                       "preserves sharp edges (e.g. ~30-60 for hard-surface)."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, mesh: Types.MESH, crease_angle: float) -> IO.NodeOutput:
        crease = None if crease_angle >= 180.0 else float(crease_angle)
        batch_size = mesh.vertices.shape[0]

        if crease is None:
            # Fully smooth: topology is unchanged, so just attach a normals tensor that
            # matches the existing (possibly zero-padded) vertex layout and keep all fields.
            normals_padded = torch.zeros_like(mesh.vertices)
            for i in range(batch_size):
                v_i, f_i, _, _, _ = get_mesh_batch_item(mesh, i)
                if v_i.shape[0] == 0 or f_i.shape[0] == 0:
                    continue
                n_i = _smooth_vertex_normals(v_i.cpu().numpy().astype(np.float32),
                                             f_i.cpu().numpy().astype(np.int64))
                normals_padded[i, :n_i.shape[0]] = torch.from_numpy(n_i).to(mesh.vertices)
            out = copy.copy(mesh)
            out.normals = normals_padded
            return IO.NodeOutput(out)

        # Crease split changes per-item vertex counts -> rebuild as a variable-size batch.
        tangents_b = mesh.tangents
        v_list, f_list, n_list = [], [], []
        c_list = [] if mesh.vertex_colors is not None else None
        u_list = [] if mesh.uvs is not None else None
        t_list = [] if tangents_b is not None else None
        for i in range(batch_size):
            v_i, f_i, c_i, u_i, _ = get_mesh_batch_item(mesh, i)
            if v_i.shape[0] == 0 or f_i.shape[0] == 0:
                continue
            dev = v_i.device
            vo, fo, no, remap = _compute_vertex_face_normals(
                v_i.cpu().numpy().astype(np.float32),
                f_i.cpu().numpy().astype(np.int64), crease)
            remap_t = torch.from_numpy(remap)
            v_list.append(torch.from_numpy(vo).to(dev, mesh.vertices.dtype))
            f_list.append(torch.from_numpy(fo.astype(np.int64)).to(dev, mesh.faces.dtype))
            n_list.append(torch.from_numpy(no).to(dev, mesh.vertices.dtype))
            if c_list is not None:
                c_list.append(c_i[remap_t.to(c_i.device)])
            if u_list is not None:
                u_list.append(u_i[remap_t.to(u_i.device)])
            if t_list is not None:
                # Remap (not recompute) so TANGENT keeps the baked basis; split verts copy theirs.
                t_i = tangents_b[i, :v_i.shape[0]]
                t_list.append(t_i[remap_t.to(t_i.device)])
        if not v_list:
            return IO.NodeOutput(mesh)
        out = pack_variable_mesh_batch(
            v_list, f_list, colors=c_list, uvs=u_list,
            texture=mesh.texture, unlit=mesh.unlit,
            normals=n_list, metallic_roughness=mesh.metallic_roughness,
            tangents=t_list, normal_map=mesh.normal_map,
            occlusion_in_mr=mesh.occlusion_in_mr,
            material=mesh.material, emissive=mesh.emissive)
        out.face_material_ids = mesh.face_material_ids
        out.material_slots = mesh.material_slots
        return IO.NodeOutput(out)


class PostProcessMeshExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            FillHoles,
            WeldVertices,
            DecimateMesh,
            RemeshMesh,
            UnwrapMesh,
            RenderUVAtlas,
            PaintMesh,
            BakeTextureFromVoxel,
            MeshTextureToImage,
            ApplyTextureToMesh,
            BakeNormalMapFromMesh,
            BakeAmbientOcclusion,
            RenderMesh,
            BakeTextureFromViews,
            MeshSmoothNormals,
        ]


async def comfy_entrypoint() -> PostProcessMeshExtension:
    return PostProcessMeshExtension()
