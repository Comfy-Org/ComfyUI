import itertools

import torch
import torch.nn.functional as F
from typing_extensions import override

import comfy.model_management
import node_helpers
from comfy.ldm.trellis2.vae import flexible_dual_grid_to_mesh
from comfy_api.latest import ComfyExtension, IO, Types
from comfy_extras.nodes_mesh_postprocess import _barycentric, _build_triangle_bvh, _closest_points_on_mesh_bvh
from comfy_extras.nodes_save_3d import get_mesh_batch_item, pack_variable_mesh_batch

PATCH = 8
DINO_LAYERS = (3, 7, 15, 31)  # the reference concatenates the outputs of DINOv3 blocks 4, 8, 16 and 32
IMAGE_SIZE = 1536  # the cutout is resized to this first, then to the stage resolution
SURFACE_LEVEL = {512: 0.1}  # SDF level of the extracted surface per stage, 0 otherwise
VOXEL_CHUNK = 1 << 22  # triangle/voxel candidate pairs tested at once
MAX_EDGE = 4.0  # triangles are split until no edge is longer, in voxels
CUBE_CORNERS = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0))  # (x, y, z) offsets
CUBE_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
# flexible_dual_grid_to_mesh joins the four cells around the x, y and z edges running from these corners to corner 6
OWNED_EDGES = (2, 5, 7)
CELL_CHUNK = 1 << 20  # cells tested at once
SDF_CHUNK = 1 << 22  # samples given their closest surface point at once
SDF_UNIT = 2.0  # the model's SDF is the signed distance in units of 2 samples, clamped to [-1, 1], negative inside
STAGES = (512, 1024, 1536)
# the views besides the front: the quarter turns about +y that bring their camera to +z (the model's turn), and their camera direction
VIEWS = {"left": (1, (1.0, 0.0, 0.0)), "back": (2, (0.0, 0.0, -1.0)), "right": (3, (-1.0, 0.0, 0.0))}
VIEW_SHARPNESS = 8  # power of the facing cosine in the view weights: views blend within about 10 degrees of the diagonals
FRONT_FLOOR = 1e-4  # weight of the front view, so it takes the patches no view faces (tops, undersides)
FLOAT_MAX = torch.finfo(torch.float32).max


def _prepare_image(image, mask):
    """The reference cutout [3, 1536, 1536]: the subject's bounding box on grey 127, in BGR, padded white to a square. A
    (nearly) empty mask, such as Load Image gives for an image without alpha, counts as no mask: the whole image is the subject."""
    foreground = mask >= 1 / 255  # the reference's 8-bit alpha > 0
    if foreground.float().mean() < 0.001:
        mask = torch.ones_like(mask)
    else:
        rows, cols = foreground.any(1).nonzero().squeeze(1), foreground.any(0).nonzero().squeeze(1)
        crop = slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)
        image, mask = image[crop], mask[crop]
    alpha = mask.unsqueeze(-1)
    rgb = (image[..., :3] * alpha + 127 / 255 * (1 - alpha)).flip(-1).movedim(-1, 0)
    h, w = rgb.shape[1:]
    side = max(h, w)
    left, top = (side - w) // 2, (side - h) // 2
    rgb = F.pad(rgb, (left, side - w - left, top, side - h - top), value=1.0)
    return F.interpolate(rgb[None], size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", antialias=True)[0]


def _triangle_box_overlap(v0, v1, v2):
    """Separating-axis test of triangles, given relative to a voxel centre, against that unit voxel."""
    hit = ((torch.minimum(torch.minimum(v0, v1), v2) <= 0.5) & (torch.maximum(torch.maximum(v0, v1), v2) >= -0.5)).all(1)
    e0, e1, e2 = v1 - v0, v2 - v1, v0 - v2
    for e in (e0, e1, e2):
        zero = torch.zeros_like(e[:, 0])
        for axis in (torch.stack([zero, e[:, 2], -e[:, 1]], 1), torch.stack([-e[:, 2], zero, e[:, 0]], 1), torch.stack([e[:, 1], -e[:, 0], zero], 1)):
            p = torch.stack([(v0 * axis).sum(1), (v1 * axis).sum(1), (v2 * axis).sum(1)], 1)
            radius = 0.5 * axis.abs().sum(1)
            hit &= (p.min(1).values <= radius) & (p.max(1).values >= -radius)
    normal = torch.cross(e0, e1, dim=1)
    return hit & ((normal * v0).sum(1).abs() <= 0.5 * normal.abs().sum(1))


def _surface_patches(tris, resolution):
    """Coords [N, 3] of the 8^3 patches holding the voxels touched by the triangles [F, 3, 3], given in voxel units with
    voxel i spanning [i, i + 1]. Each voxel also claims its +1 neighbours, so the cells it starts have all their corner samples."""
    # big triangles are bisected at their longest edge first, so the candidates follow the area (or a sliver's length)
    # instead of the bounding box volume
    device = tris.device
    while True:
        lengths = (tris.roll(-1, 1) - tris).norm(dim=-1)  # edge k runs from corner k to k + 1
        longest = lengths.argmax(1)
        big = lengths.gather(1, longest.unsqueeze(1)).squeeze(1) > MAX_EDGE
        if not big.any():
            break
        corners = (longest[big].unsqueeze(1) + torch.arange(3, device=device)) % 3
        t = tris[big].gather(1, corners.unsqueeze(2).expand(-1, -1, 3))
        m = (t[:, 0] + t[:, 1]) / 2
        tris = torch.cat([tris[~big], torch.stack([t[:, 0], m, t[:, 2]], 1), torch.stack([m, t[:, 1], t[:, 2]], 1)])
    grid = resolution // PATCH
    occupied = torch.zeros(grid ** 3, dtype=torch.bool, device=device)
    # the overlap test is inclusive, so a voxel the triangle only touches at its upper face counts too
    lo = (tris.amin(1).ceil() - 1).clamp(0, resolution - 1).long()
    extent = tris.amax(1).floor().clamp(0, resolution - 1).long() - lo + 1
    pairs = extent.prod(1)
    ends = pairs.cumsum(0)
    stops = torch.searchsorted(ends, torch.arange(VOXEL_CHUNK, int(ends[-1]) + VOXEL_CHUNK, VOXEL_CHUNK, device=device), right=True).tolist()
    start = 0
    for stop in stops:
        if stop <= start:
            continue
        tri = torch.arange(start, stop, device=device).repeat_interleave(pairs[start:stop])
        local = torch.arange(tri.shape[0], device=device) - (ends[tri] - pairs[tri] - (ends[start] - pairs[start]))
        ext = extent[tri]
        voxel = lo[tri] + torch.stack([local // (ext[:, 1] * ext[:, 2]), local // ext[:, 2] % ext[:, 1], local % ext[:, 2]], 1)
        rel = tris[tri] - (voxel.float() + 0.5).unsqueeze(1)
        voxel = voxel[_triangle_box_overlap(rel[:, 0], rel[:, 1], rel[:, 2])]
        low, high = voxel // PATCH, (voxel + 1).clamp(max=resolution - 1) // PATCH
        for x, y, z in itertools.product((low, high), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
        start = stop
    return occupied.view(grid, grid, grid).nonzero().int()


def _mesh_patches(vertices, faces, resolution):
    """Patch coords of the mesh fitted into the grid, and the (center, scale) of the fit: a vertex v lands at the normalized
    position u = (v - center) * scale / 2 in [-0.5, 0.5], which is sample (u + 0.5) * (resolution - 1) of the grid. Faces
    with non-finite vertices are dropped; nothing left, or a single point, gives no patches."""
    faces = faces[vertices.isfinite().all(1)[faces].all(1)]
    empty = torch.zeros((0, 3), dtype=torch.int32, device=vertices.device)
    if faces.shape[0] == 0:
        return empty, torch.zeros(3, device=vertices.device), 1.0
    used = vertices[faces.unique()]
    low, high = used.amin(0), used.amax(0)
    # halved, the bbox math stays finite for coordinates near the float32 limit
    center = low / 2 + high / 2
    half_extent = float((high / 2 - low / 2).max())
    if half_extent < torch.finfo(torch.float32).tiny:
        return empty, center, 1.0
    scale = 0.95 / half_extent
    return _surface_patches((((vertices - center) * (scale / 2) + 0.5) * (resolution - 1))[faces], resolution), center, scale


def _mesh_sdf(vertices, faces, coords, resolution):
    """The model's SDF of the mesh (vertices in sample units) at the samples of each patch, [N, 512]. The sign comes from
    the angle-weighted pseudonormal of the closest feature, exact for closed meshes and local around holes."""
    device = vertices.device
    vertices, inverse = vertices.unique(dim=0, return_inverse=True)  # welded, so edges and corners see all their faces
    faces = inverse[faces]
    tri = vertices[faces]
    normal = F.normalize(torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=1), dim=1)
    angle = torch.acos((F.normalize(tri.roll(-1, 1) - tri, dim=2) * F.normalize(tri.roll(1, 1) - tri, dim=2)).sum(2).clamp(-1, 1))
    vertex_normal = torch.zeros_like(vertices).index_add_(0, faces.flatten(), (angle.unsqueeze(2) * normal.unsqueeze(1)).flatten(0, 1))
    edges = torch.stack([faces, faces.roll(-1, 1)], 2).sort(2).values  # edge k runs from corner k to k + 1
    keys, edge_index = (edges[..., 0] * vertices.shape[0] + edges[..., 1]).unique(return_inverse=True)
    edge_normal = torch.zeros(keys.shape[0], 3, device=device).index_add_(0, edge_index.flatten(), normal.repeat_interleave(3, 0))
    bvh = _build_triangle_bvh(tri)
    i = torch.arange(PATCH ** 3, device=device)
    local = torch.stack([i // PATCH ** 2, i // PATCH % PATCH, i % PATCH], 1)
    level = SURFACE_LEVEL.get(resolution, 0.0)
    out = []
    for patches in (coords.long() * PATCH).split(SDF_CHUNK // PATCH ** 3):
        q = (patches.unsqueeze(1) + local).flatten(0, 1).float()
        p, f = _closest_points_on_mesh_bvh(q, tri, bvh, return_face=True)
        f = f.long()
        bary = _barycentric(p, tri[f])
        # a closest point on an edge or corner takes that feature's pseudonormal; the corner with the largest coordinate,
        # or the edge opposite the smallest one
        zero = bary < 1e-4
        pseudo = torch.where((zero.sum(1) >= 2).unsqueeze(1), vertex_normal[faces[f, bary.argmax(1)]],
                             torch.where(zero.any(1, keepdim=True), edge_normal[edge_index[f, (bary.argmin(1) + 1) % 3]], normal[f]))
        d = q - p
        sdf = torch.where((d * pseudo).sum(1) < 0, -d.norm(dim=1), d.norm(dim=1))
        out.append((sdf / SDF_UNIT + level).clamp(-1, 1).view(-1, PATCH ** 3))
    return torch.cat(out)


def _view_weights(sdf, coords, resolution, directions):
    """How much each patch faces each view, given by its camera direction [V, 3]: the positive facing cosine to the
    VIEW_SHARPNESS, [V, N]. The normal is the mean SDF gradient over the patch and its 26 neighbours, so patches without
    surface take their neighbours' and the weights change smoothly between patches."""
    s = sdf.view(-1, PATCH, PATCH, PATCH)
    gradient = []
    for dim in (1, 2, 3):
        a, b = s.narrow(dim, 0, PATCH - 1), s.narrow(dim, 1, PATCH - 1)
        unclamped = (a.abs() < 1) & (b.abs() < 1)
        gradient.append(((b - a) * unclamped).sum((1, 2, 3)) / unclamped.sum((1, 2, 3)).clamp(min=1))
    grid = resolution // PATCH
    dense = torch.zeros(3, grid, grid, grid, device=sdf.device)
    index = tuple(coords.long().T)
    dense[(slice(None),) + index] = torch.stack(gradient)
    normal = F.normalize(F.avg_pool3d(dense[None], 3, stride=1, padding=1)[0][(slice(None),) + index], dim=0)
    return (directions @ normal).clamp(min=0) ** VIEW_SHARPNESS


def _paint_darkness(vertices, faces, colors, coords):
    """How dark the paint is (1 - mean RGB) at the surface point closest to each patch centre (vertices in sample units)."""
    tri = vertices[faces]
    centre = coords.float() * PATCH + (PATCH - 1) / 2
    p, f = _closest_points_on_mesh_bvh(centre, tri, _build_triangle_bvh(tri), return_face=True)
    f = f.long()
    return (1 - (colors[faces[f], :3] * _barycentric(p, tri[f]).unsqueeze(2)).sum(1).mean(1)).clamp(0, 1)


def _fade(values, coords, resolution):
    """Per-patch values averaged with the patch's existing 26 neighbours, so a regenerated area fades in over a patch."""
    grid = resolution // PATCH
    dense = torch.zeros(2, grid, grid, grid, device=values.device)
    index = tuple(coords.long().T)
    dense[(slice(None),) + index] = torch.stack([values, torch.ones_like(values)])
    pooled = F.avg_pool3d(dense[None], 3, stride=1, padding=1)[0][(slice(None),) + index]
    return pooled[0] / pooled[1]


def _sparse_surface_nets(sdf, coords, resolution):
    """Surface Nets over the cells whose 8 corner samples all exist: a vertex per surface cell at the mean of its edge
    crossings, a quad per crossed edge. sdf [N, 512] holds each patch's samples, already offset by the surface level.
    Returns vertices in sample units and faces."""
    device = sdf.device
    r, grid = resolution, resolution // PATCH
    sdf = sdf.reshape(-1)
    patch_index = torch.full((grid,) * 3, -1, dtype=torch.int32, device=device)
    patch_index[tuple(coords.long().T)] = torch.arange(coords.shape[0], dtype=torch.int32, device=device)

    def sample(p):
        """Flat sample index of grid points p [..., 3], -1 where no patch holds them or they lie on the last plane."""
        q = torch.div(p, PATCH, rounding_mode="floor").clamp_(max=grid - 1)
        held = patch_index[q[..., 0], q[..., 1], q[..., 2]]
        local = p - q * PATCH
        index = held * PATCH ** 3 + (local[..., 0] * PATCH + local[..., 1]) * PATCH + local[..., 2]
        return torch.where((held >= 0) & (p < r - 1).all(-1), index, -1)

    i = torch.arange(PATCH ** 3, dtype=torch.int32, device=device)
    local = torch.stack([i // PATCH ** 2, i // PATCH % PATCH, i % PATCH], 1)
    corners = torch.tensor(CUBE_CORNERS, dtype=torch.int32, device=device)
    edges = torch.tensor(CUBE_EDGES, device=device)
    edge_start, edge_end = corners[edges[:, 0]].float(), corners[edges[:, 1]].float()
    owned = torch.tensor(OWNED_EDGES, device=device)
    cells, offsets, crossed, inside_first = [], [], [], []
    for patches in (coords.int() * PATCH).split(CELL_CHUNK // PATCH ** 3):
        points = (patches.unsqueeze(1) + local).reshape(-1, 1, 3)
        index = sample(points + corners)
        inside = sdf[index] < 0
        surface = (index >= 0).all(1) & inside.any(1) & ~inside.all(1)
        s, inside = sdf[index[surface]], inside[surface]
        cut = inside[:, edges[:, 0]] != inside[:, edges[:, 1]]
        t = torch.where(cut, s[:, edges[:, 0]] / (s[:, edges[:, 0]] - s[:, edges[:, 1]]), 0.0).unsqueeze(-1)
        crossings = (edge_start + (edge_end - edge_start) * t) * cut.unsqueeze(-1)
        cells.append(points[surface, 0])
        offsets.append(crossings.sum(1) / cut.sum(1, keepdim=True))
        crossed.append(inside[:, owned] != inside[:, 6:7])
        inside_first.append(inside[:, owned])
    cells, offsets, crossed, inside_first = torch.cat(cells), torch.cat(offsets), torch.cat(crossed), torch.cat(inside_first)
    # the quads face -axis, so those whose edge leaves the inside towards +axis are flipped
    faces = []
    for flip in (True, False):
        vertices, f = flexible_dual_grid_to_mesh(cells, offsets, crossed & (inside_first == flip), None, [[0, 0, 0], [r, r, r]], grid_size=r)
        faces.append(f.flip(1) if flip else f)
    return vertices, torch.cat(faces)


def _encode_views(clip_vision, views, resolutions):
    """DINOv3 features of each view [(image, mask)] at each stage resolution: {resolution: [B, views, tokens, channels]}."""
    encode_device = clip_vision.load_device
    batch = views[0][0].shape[0]
    pixels = torch.cat([torch.stack([_prepare_image(image[i % image.shape[0]].to(encode_device), mask[i % mask.shape[0]].to(encode_device))
                                     for i in range(batch)]) for image, mask in views])
    mean = torch.tensor(clip_vision.image_mean, device=encode_device).view(1, 3, 1, 1)
    std = torch.tensor(clip_vision.image_std, device=encode_device).view(1, 3, 1, 1)
    comfy.model_management.load_model_gpu(clip_vision.patcher)
    contexts = {}
    for resolution in resolutions:
        stage_pixels = pixels if resolution == IMAGE_SIZE else F.interpolate(pixels, size=(resolution, resolution), mode="bicubic", antialias=True)
        cond = torch.cat(clip_vision.model.get_intermediate_sequences((stage_pixels - mean) / std, DINO_LAYERS), dim=-1)
        contexts[resolution] = cond.to(comfy.model_management.intermediate_device()).unflatten(0, (len(views), batch)).transpose(0, 1).contiguous()
    return contexts


def _stage(images, meshes, keep, resolution):
    """positive, negative and latent of one stage: the meshes [(vertices, faces)] voxelized at `resolution`, with that
    resolution's features of the views in `images`, and with a kept mesh [(vertices, faces, colors)] its SDF outside the paint."""
    if resolution not in images["contexts"]:
        raise ValueError(f"Direct3D-V3: the conditioning holds no image features for a {resolution} stage, as its first stage ran at a higher resolution.")
    device = comfy.model_management.get_torch_device()
    contexts = images["contexts"][resolution]
    directions = torch.tensor([(0.0, 0.0, 1.0)] + [VIEWS[side][1] for side in images["views"]], device=device)
    coords, frames, sdfs, regenerate, view_weights = [], [], [], [], []
    for i, (vertices, faces) in enumerate(meshes):
        c, center, scale = _mesh_patches(vertices, faces, resolution)
        faces = faces[vertices.isfinite().all(1)[faces].all(1)]
        sdf_vertices, sdf_faces = ((vertices - center) * (scale / 2) + 0.5) * (resolution - 1), faces
        if keep is not None:
            kept_vertices, kept_faces, colors = (t.to(device) for t in keep[i % len(keep)])
            kept_vertices = ((kept_vertices - center) * (scale / 2) + 0.5) * (resolution - 1)
            # only faces inside the grid can be kept, which also drops non-finite and far-off vertices
            kept_faces = kept_faces[((kept_vertices >= 0) & (kept_vertices <= resolution - 1)).all(1)[kept_faces].all(1)]
            if kept_faces.shape[0] == 0:  # nothing to keep: the whole stage regenerates
                regenerate.append(torch.ones(c.shape[0]))
            else:
                sdf_vertices, sdf_faces = kept_vertices, kept_faces
                # painted patches take their shape from the mesh, the rest from the kept mesh, which gives the latent everywhere
                grid = resolution // PATCH
                union = torch.cat([c, _surface_patches(sdf_vertices[sdf_faces], resolution)]).unique(dim=0)
                key = (union[:, 0].long() * grid + union[:, 1]) * grid + union[:, 2]
                # creases the brush missed rise to their surroundings' darkness, and the paint fades out over the next patch
                darkness = _paint_darkness(sdf_vertices, sdf_faces, colors, union)
                darkness = torch.maximum(darkness, _fade(darkness, union, resolution))
                own = torch.isin(key, (c[:, 0].long() * grid + c[:, 1]) * grid + c[:, 2]) | (darkness < 0.5)
                c = union[own]
                regenerate.append(darkness[own].cpu())
        sdf = _mesh_sdf(sdf_vertices, sdf_faces, c, resolution) if c.shape[0] else torch.zeros(0, PATCH ** 3, device=device)
        if images["views"]:
            weights = _view_weights(sdf, c, resolution, directions)
            weights[0] += FRONT_FLOOR
            view_weights.append((weights[1:] / weights.sum(0)).cpu())
        coords.append(c.cpu())
        sdfs.append(sdf.cpu())
        frames.append({"center": center.cpu(), "scale": scale})
    counts = [c.shape[0] for c in coords]
    extras = {"direct3d_coords": torch.cat(coords), "direct3d_coord_counts": counts, "direct3d_resolution": resolution}
    if images["views"]:
        extras.update({"direct3d_view_weights": torch.cat(view_weights, 1), "direct3d_view_turns": [VIEWS[side][0] for side in images["views"]]})
    # the latent starts as the mesh's own SDF, so denoise below 1 refines the mesh instead of regenerating it
    samples = torch.zeros(len(counts), PATCH ** 3, max(counts), 1)
    for i, sdf in enumerate(sdfs):
        samples[i, :, :counts[i], 0] = sdf.T
    latent = {"samples": samples, "direct3d_frames": frames, **extras}
    if keep is not None:
        latent["direct3d_keep"] = keep
        noise_mask = torch.zeros(len(counts), 1, max(counts), 1)
        for i, w in enumerate(regenerate):
            noise_mask[i, 0, :counts[i], 0] = w
        latent["noise_mask"] = noise_mask
    positive = node_helpers.conditioning_set_values([[contexts[:, 0], {}]], {**extras, "direct3d_images": images})
    if images["views"]:
        positive = node_helpers.conditioning_set_values(positive, {"direct3d_view_context": contexts[:, 1:]})
    # The reference's negative is zeros_like(cond); the model skips the cross-attention of an all-zero context, so a single
    # zero token is the same negative without the memory.
    negative = node_helpers.conditioning_set_values([[contexts.new_zeros(contexts.shape[0], 1, contexts.shape[-1]), {}]], extras)
    return IO.NodeOutput(positive, negative, latent)


def _decode(samples):
    """Surface Nets of every latent row in the frame of the mesh it came from: [(vertices, faces)] on the torch device."""
    resolution = samples["direct3d_resolution"]
    counts = samples["direct3d_coord_counts"]
    items = samples["direct3d_coords"].split(counts)
    device = comfy.model_management.get_torch_device()
    meshes = []
    for row in range(samples["samples"].shape[0]):
        i = row % len(counts)  # latent rows cycle through the meshes, as in sampling
        frame = samples["direct3d_frames"][i]
        sdf = samples["samples"][row, :, :counts[i], 0].transpose(0, 1).to(device, torch.float32) - SURFACE_LEVEL.get(resolution, 0.0)
        v, f = _sparse_surface_nets(sdf, items[i].to(device), resolution)
        # a fit to coordinates near the float32 limit could overflow on the way back
        v = ((v / (resolution - 1) - 0.5) * min(2 / frame["scale"], FLOAT_MAX) + frame["center"].to(device)).clamp(-FLOAT_MAX, FLOAT_MAX)
        meshes.append((v, f))
    return meshes


class Direct3DV3Conditioning(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3Conditioning",
            display_name="Direct3D-V3 Conditioning",
            category="model/conditioning/direct3d_v3",
            description="Encodes the images and voxelizes the mesh into the sparse structure of the first Direct3D-V3 stage. The stages are "
                        "512, 1024 and 1536, each with its own model; the cascade can start at any of them, and Direct3D-V3 Upsample Stage "
                        "sets up the later ones.",
            inputs=[
                IO.ClipVision.Input("clip_vision", tooltip="DINOv3 ViT-H/16+."),
                IO.Image.Input("image", tooltip="The front image, aligned with the mesh. Clay renders or normal-map images give the most surface detail; detail that is "
                                              "only painted in a colour photo is mostly lost."),
                IO.Combo.Input("resolution", options=[str(r) for r in STAGES], default="512",
                               tooltip="SDF grid of this stage; use the model of the same resolution. The images are also encoded for the later stages."),
                IO.Mesh.Input("mesh", optional=True, tooltip="The coarse mesh in the orientation of the front image. Without it the cascade starts from inpaint_mesh."),
                IO.Mask.Input("mask", optional=True, tooltip="Foreground mask, e.g. from Remove Background. Without one the whole image is the subject."),
                IO.Mesh.Input("inpaint_mesh", optional=True,
                              tooltip="The mesh to keep, in the frame of the mesh, with the area to regenerate painted dark in its vertex colours "
                                      "(white keeps, grey partly). Every stage keeps it outside the paint; inside, the shape comes from the previous "
                                      "stage, so the 512 stage can reshape it. Use Differential Diffusion on each stage's model."),
                *[input for side in VIEWS for input in (
                    IO.Image.Input(f"{side}_image", optional=True,
                                   tooltip=f"The character's {side} side, seen square on, framed (same scale and height) and lit like the front image. "
                                           "Every step also predicts the mesh from this view, blended in where the surface faces it."),
                    IO.Mask.Input(f"{side}_mask", optional=True, tooltip=f"Foreground mask of the {side} image."))],
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip_vision, image, resolution, mesh=None, mask=None, inpaint_mesh=None, **sides) -> IO.NodeOutput:
        resolution = int(resolution)
        if mesh is None and inpaint_mesh is None:
            raise ValueError("Direct3D-V3: connect a mesh or an inpaint_mesh to refine.")

        def fit_mask(m, images):
            if m is None:
                return torch.ones(images.shape[:3])
            return F.interpolate(m.unsqueeze(1), size=images.shape[1:3], mode="bilinear").squeeze(1) if m.shape[1:] != images.shape[1:3] else m

        views = [side for side in VIEWS if sides.get(f"{side}_image") is not None]
        contexts = _encode_views(clip_vision, [(image, fit_mask(mask, image))] + [(sides[f"{side}_image"], fit_mask(sides.get(f"{side}_mask"), sides[f"{side}_image"]))
                                                                                  for side in views],
                                 [r for r in STAGES if r >= resolution])
        device = comfy.model_management.get_torch_device()
        keep = None
        if inpaint_mesh is not None:
            keep = []
            for i in range(inpaint_mesh.vertices.shape[0]):
                vertices, faces, colors = get_mesh_batch_item(inpaint_mesh, i)[:3]
                if colors is None:
                    raise ValueError("Direct3D-V3: inpaint_mesh has no vertex colours to read the painted area from.")
                keep.append((vertices.float(), faces.long(), colors.float()))
        source = mesh if mesh is not None else inpaint_mesh
        meshes = []
        for i in range(source.vertices.shape[0]):
            vertices, faces = get_mesh_batch_item(source, i)[:2]
            meshes.append((vertices.to(device, torch.float32), faces.to(device).long()))
        return _stage({"contexts": contexts, "views": views}, meshes, keep, resolution)


class Direct3DV3UpsampleStage(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3UpsampleStage",
            display_name="Direct3D-V3 Upsample Stage",
            category="model/conditioning/direct3d_v3",
            description="Sets up the next stage of the cascade from the previous stage's sampled latent: decodes it and voxelizes it at the "
                        "higher resolution, with the image features and the kept mesh of the first stage.",
            inputs=[
                IO.Conditioning.Input("positive", tooltip="The positive of the previous stage."),
                IO.Latent.Input("samples", tooltip="The previous stage's sampled latent."),
                IO.Combo.Input("resolution", options=[str(r) for r in STAGES[1:]], default="1024", tooltip="SDF grid of this stage; use the model of the same resolution."),
            ],
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, positive, samples, resolution) -> IO.NodeOutput:
        images = positive[0][1].get("direct3d_images")
        if images is None:
            raise ValueError("Direct3D-V3: the positive comes from no Direct3D-V3 Conditioning.")
        meshes = [(v, f.long()) for v, f in _decode(samples)]
        return _stage(images, meshes, samples.get("direct3d_keep"), int(resolution))


class Direct3DV3Decode(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3Decode",
            display_name="Direct3D-V3 Decode",
            category="model/latent/direct3d_v3",
            description="Extracts the surface of the sampled SDF (Surface Nets) in the frame of the input mesh.",
            inputs=[IO.Latent.Input("samples")],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, samples) -> IO.NodeOutput:
        meshes = _decode(samples)
        vertices, faces = [v.cpu() for v, _ in meshes], [f.int().cpu() for _, f in meshes]
        if len(vertices) == 1:
            return IO.NodeOutput(Types.MESH(vertices=vertices[0].unsqueeze(0), faces=faces[0].unsqueeze(0)))
        return IO.NodeOutput(pack_variable_mesh_batch(vertices, faces))


class Direct3DV3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            Direct3DV3Conditioning,
            Direct3DV3UpsampleStage,
            Direct3DV3Decode,
        ]


async def comfy_entrypoint() -> Direct3DV3Extension:
    return Direct3DV3Extension()
