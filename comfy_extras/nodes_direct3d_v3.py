import itertools
import logging

import torch
import torch.nn.functional as F
from typing_extensions import override

import comfy.model_management
import node_helpers
from comfy.ldm.trellis2.vae import flexible_dual_grid_to_mesh
from comfy_api.latest import ComfyExtension, IO, Types
from comfy_extras.nodes_mesh_postprocess import (_barycentric, _build_triangle_bvh, _closest_points_on_mesh_bvh, _mesh_face_count,
                                                 _prepare_gpu_mesh_processing, bake_texture_from_voxel_fn)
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
# the views besides the front: the rotation that brings their camera to +z (the model's turn: new axis i is old axis axes[i],
# mirrored where flips[i]), their camera direction, and how their image shows the subject. Top and bottom are the poles
# Create Camera Orbit adds around the front camera.
VIEWS = {"left": (((2, 1, 0), (True, False, False)), (1.0, 0.0, 0.0), "left side, seen square on"),
         "back": (((0, 1, 2), (True, False, True)), (0.0, 0.0, -1.0), "back side, seen square on"),
         "right": (((2, 1, 0), (False, False, True)), (-1.0, 0.0, 0.0), "right side, seen square on"),
         "top": (((0, 2, 1), (False, True, False)), (0.0, 1.0, 0.0), "top, seen from straight above with its back at the top of the image"),
         "bottom": (((0, 2, 1), (True, True, True)), (0.0, -1.0, 0.0), "underside, seen from straight below with its back at the top of the image")}
VIEW_SHARPNESS = 8  # power of the facing cosine in the view weights: views blend within about 10 degrees of the diagonals
FRONT_FLOOR = 1e-4  # weight of the front view, so it takes the patches no given view faces
FRONT = (0.0, 0.0, 1.0)  # camera direction of the front view
HIDDEN = 1e-3  # share of its weight an albedo view keeps on surface that something else hides from it
HIDDEN_DEPTH = PATCH  # voxels a surface must lie behind the first one along the view to count as hidden
FLOAT_MAX = torch.finfo(torch.float32).max
TEXTURE_RESOLUTION = 1024  # voxel grid and image size of the albedo model
TEXTURE_FILL = 0.99999  # share of its grid the mesh fills for the albedo model (0.95 for the SDF stages)
TEXTURE_MARGIN = 1.06  # the albedo reference's square is this much wider than the subject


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


def _prepare_texture_image(image, mask):
    """The albedo model's reference [3, 1024, 1024], in RGB on black: the subject's bounding box centred in a square
    TEXTURE_MARGIN wider. A mask of everything or (nearly) nothing counts as no mask: the whole image is fitted into the square."""
    foreground = mask >= 0.5  # the reference's 8-bit alpha >= 128
    if foreground.all() or foreground.float().mean() < 0.001:
        rgb, margin = image[..., :3], 1.0
    else:
        rows, cols = foreground.any(1).nonzero().squeeze(1), foreground.any(0).nonzero().squeeze(1)
        crop = slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)
        rgb, margin = (image[..., :3] * mask.unsqueeze(-1))[crop], TEXTURE_MARGIN
    h, w = rgb.shape[:2]
    scale = TEXTURE_RESOLUTION / (margin * max(h, w))
    height, width = max(1, round(h * scale)), max(1, round(w * scale))
    rgb = F.interpolate(rgb.movedim(-1, 0)[None], size=(height, width), mode="bicubic", antialias=True)[0].clamp(0, 1)
    top, left = (TEXTURE_RESOLUTION - height) // 2, (TEXTURE_RESOLUTION - width) // 2
    return F.pad(rgb, (left, TEXTURE_RESOLUTION - width - left, top, TEXTURE_RESOLUTION - height - top))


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


def _split_triangles(tris):
    """The triangles [F, 3, 3] with the big ones bisected at their longest edge, so the voxel candidates follow the area (or
    a sliver's length) instead of the bounding box volume."""
    device = tris.device
    while True:
        lengths = (tris.roll(-1, 1) - tris).norm(dim=-1)  # edge k runs from corner k to k + 1
        longest = lengths.argmax(1)
        big = lengths.gather(1, longest.unsqueeze(1)).squeeze(1) > MAX_EDGE
        if not big.any():
            return tris
        corners = (longest[big].unsqueeze(1) + torch.arange(3, device=device)) % 3
        t = tris[big].gather(1, corners.unsqueeze(2).expand(-1, -1, 3))
        m = (t[:, 0] + t[:, 1]) / 2
        tris = torch.cat([tris[~big], torch.stack([t[:, 0], m, t[:, 2]], 1), torch.stack([m, t[:, 1], t[:, 2]], 1)])


def _touched_voxels(tris, resolution):
    """The voxels [M, 3] touched by the split triangles [F, 3, 3], given in voxel units with voxel i spanning [i, i + 1],
    and the triangle [M] touching each, in chunks."""
    device = tris.device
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
        hit = _triangle_box_overlap(rel[:, 0], rel[:, 1], rel[:, 2])
        yield voxel[hit], tri[hit]
        start = stop


def _surface_patches(tris, resolution):
    """Coords [N, 3] of the 8^3 patches holding the voxels touched by the triangles [F, 3, 3], given in voxel units with
    voxel i spanning [i, i + 1]. Each voxel also claims its +1 neighbours, so the cells it starts have all their corner samples."""
    grid = resolution // PATCH
    occupied = torch.zeros(grid ** 3, dtype=torch.bool, device=tris.device)
    for voxel, _ in _touched_voxels(_split_triangles(tris), resolution):
        low, high = voxel // PATCH, (voxel + 1).clamp(max=resolution - 1) // PATCH
        for x, y, z in itertools.product((low, high), repeat=3):
            occupied[(x[:, 0] * grid + y[:, 1]) * grid + z[:, 2]] = True
    return occupied.view(grid, grid, grid).nonzero().int()


def _fit(vertices, faces, fill):
    """The faces with finite vertices, and the (center, scale) fitting them into the grid: a vertex v lands at the normalized
    position u = (v - center) * scale / 2, and the longest side spans `fill` of [-0.5, 0.5]. The scale is None when no
    faces, or a single point, are left."""
    faces = faces[vertices.isfinite().all(1)[faces].all(1)]
    if faces.shape[0] == 0:
        return faces, torch.zeros(3, device=vertices.device), None
    used = vertices[faces.unique()]
    low, high = used.amin(0), used.amax(0)
    # halved, the bbox math stays finite for coordinates near the float32 limit
    center = low / 2 + high / 2
    half_extent = float((high / 2 - low / 2).max())
    return faces, center, fill / half_extent if half_extent >= torch.finfo(torch.float32).tiny else None


def _mesh_patches(vertices, faces, resolution):
    """Patch coords of the mesh fitted into the grid, and the (center, scale) of the fit (see _fit); u is sample
    (u + 0.5) * (resolution - 1) of the grid. Nothing left to fit gives no patches."""
    faces, center, scale = _fit(vertices, faces, 0.95)
    if scale is None:
        return torch.zeros((0, 3), dtype=torch.int32, device=vertices.device), center, 1.0
    return _surface_patches((((vertices - center) * (scale / 2) + 0.5) * (resolution - 1))[faces], resolution), center, scale


def _voxel_slots(voxel):
    """The flat grid index of the patch holding each albedo voxel [M, 3], and the voxel's index in it."""
    grid = TEXTURE_RESOLUTION // PATCH
    p, v = voxel // PATCH, voxel % PATCH
    return (p[:, 0] * grid + p[:, 1]) * grid + p[:, 2], (v[:, 0] * PATCH + v[:, 1]) * PATCH + v[:, 2]


def _texture_voxels(vertices, faces):
    """The surface voxels of the mesh on the albedo grid: the coords [N, 3] of their 8^3 patches, their indices [M] into the
    N * 512 voxels of those, and the (center, scale) of the fit (see _fit); u is voxel (u + 0.5) * TEXTURE_RESOLUTION."""
    faces, center, scale = _fit(vertices, faces, TEXTURE_FILL)
    if scale is None:
        empty = torch.zeros((0, 3), dtype=torch.int32, device=vertices.device)
        return empty, empty[:, 0].long(), center, 1.0
    grid = TEXTURE_RESOLUTION // PATCH
    occupied = torch.zeros(grid ** 3, PATCH ** 3, dtype=torch.bool, device=vertices.device)
    tris = _split_triangles((((vertices - center) * (scale / 2) + 0.5) * TEXTURE_RESOLUTION)[faces])
    for voxel, _ in _touched_voxels(tris, TEXTURE_RESOLUTION):
        occupied[_voxel_slots(voxel)] = True
    held = occupied.any(1)
    return held.view(grid, grid, grid).nonzero().int(), occupied[held].flatten().nonzero().squeeze(1), center, scale


def _voxel_coords(coords, voxels):
    """The coords [M, 3] of the voxels with the given indices [M] into the voxels of the patches at coords [N, 3]."""
    slot = voxels % PATCH ** 3
    return coords[voxels // PATCH ** 3] * PATCH + torch.stack([slot // PATCH ** 2, slot // PATCH % PATCH, slot % PATCH], 1)


def _voxel_normals(vertices, faces, coords, voxels):
    """The surface normal [3, M] in the voxels [M] of the patches at coords [N, 3], for vertices in voxel units: the mean
    over the triangles touching the voxel, weighted by their area up to that of a voxel face."""
    grid = TEXTURE_RESOLUTION // PATCH
    tris = _split_triangles(vertices[faces])
    normal = torch.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0], dim=1) / 2
    normal /= normal.norm(dim=1, keepdim=True).clamp(min=1)
    normal = (normal * 2 ** 20).round().int()  # summed in fixed point: float sums on the GPU round differently on every run
    index = torch.zeros(grid ** 3, dtype=torch.long, device=vertices.device)
    index[_voxel_slots(coords.long() * PATCH)[0]] = torch.arange(coords.shape[0], device=vertices.device)
    total = torch.zeros(coords.shape[0] * PATCH ** 3, 3, dtype=torch.int32, device=vertices.device)
    for voxel, tri in _touched_voxels(tris, TEXTURE_RESOLUTION):
        patch, slot = _voxel_slots(voxel)
        total.index_add_(0, index[patch] * PATCH ** 3 + slot, normal[tri])
    return F.normalize(total[voxels] / 2 ** 20, dim=1, eps=1e-5).T  # sides that cancel out leave only rounding noise: no normal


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


def _view_visibility(voxel, sides):
    """The share [V + 1, M] of its weight the front view, then each view in `sides`, keeps in every surface voxel [M, 3]:
    1 for the first surface along the view's axis, HIDDEN behind it."""
    shares = []
    for direction in [FRONT] + [VIEWS[side][1] for side in sides]:
        axis = next(a for a in range(3) if direction[a])
        depth = voxel[:, axis] * int(direction[axis])
        column = voxel[:, axis - 2] * TEXTURE_RESOLUTION + voxel[:, axis - 1]
        first = torch.full((TEXTURE_RESOLUTION ** 2,), -TEXTURE_RESOLUTION, dtype=depth.dtype, device=depth.device)
        first.scatter_reduce_(0, column, depth, "amax")
        shares.append(torch.where(depth >= first[column] - HIDDEN_DEPTH, 1.0, HIDDEN))
    return torch.stack(shares)


def _patch_normals(sdf, coords, resolution):
    """The surface normal [3, N] of each patch: the mean SDF gradient over it and its 26 neighbours, so patches without
    surface take their neighbours' and the normals change smoothly between patches."""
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
    return F.normalize(F.avg_pool3d(dense[None], 3, stride=1, padding=1)[0][(slice(None),) + index], dim=0)


def _view_weights(normals, sides, visibility=1.0):
    """How much of each extra view in `sides` the prediction takes where the surface has the normals [3, M]: [V, M], by the
    positive facing cosine to the VIEW_SHARPNESS times the visibility. The front view gets the rest."""
    directions = torch.tensor([FRONT] + [VIEWS[side][1] for side in sides], device=normals.device)
    weights = (directions @ normals).clamp(min=0) ** VIEW_SHARPNESS
    weights[0] += FRONT_FLOOR
    weights *= visibility
    return weights[1:] / weights.sum(0)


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


def _fit_mask(mask, images):
    """The mask [B, H, W] at the size of the images, all ones without one."""
    if mask is None:
        return torch.ones(images.shape[:3])
    return F.interpolate(mask.unsqueeze(1), size=images.shape[1:3], mode="bilinear").squeeze(1) if mask.shape[1:] != images.shape[1:3] else mask


def _view_inputs(light, predicts):
    """The optional image and mask inputs of the extra views."""
    return [input for side, (_, _, seen) in VIEWS.items() for input in (
        IO.Image.Input(f"{side}_image", optional=True, advanced=True,
                       tooltip=f"The character's {seen}, {light} like the front image. Every step also predicts the {predicts} from each extra "
                               "view, blended in where the surface faces that view."),
        IO.Mask.Input(f"{side}_mask", optional=True, advanced=True, tooltip=f"Foreground mask of the {side} image."))]


def _given_views(front_image, front_mask, extra_views):
    """Which extra views are connected, and the (image, mask) of the front view and of each of them."""
    sides = [side for side in VIEWS if extra_views.get(f"{side}_image") is not None]
    images = [(front_image, front_mask)] + [(extra_views[f"{side}_image"], extra_views.get(f"{side}_mask")) for side in sides]
    return sides, [(image, _fit_mask(mask, image)) for image, mask in images]


def _encode_views(clip_vision, views, resolutions, prepare=_prepare_image):
    """DINOv3 features of each view [(image, mask)] at each stage resolution: {resolution: [B, views, tokens, channels]}."""
    encode_device = clip_vision.load_device
    batch = views[0][0].shape[0]
    pixels = torch.cat([torch.stack([prepare(image[i % image.shape[0]].to(encode_device), mask[i % mask.shape[0]].to(encode_device))
                                     for i in range(batch)]) for image, mask in views])
    mean = torch.tensor(clip_vision.image_mean, device=encode_device).view(1, 3, 1, 1)
    std = torch.tensor(clip_vision.image_std, device=encode_device).view(1, 3, 1, 1)
    comfy.model_management.load_model_gpu(clip_vision.patcher)
    contexts = {}
    for resolution in resolutions:
        stage_pixels = pixels if pixels.shape[-1] == resolution else F.interpolate(pixels, size=(resolution, resolution), mode="bicubic", antialias=True)
        cond = torch.cat(clip_vision.model.get_intermediate_sequences((stage_pixels - mean) / std, DINO_LAYERS), dim=-1)
        contexts[resolution] = cond.to(comfy.model_management.intermediate_device()).unflatten(0, (len(views), batch)).transpose(0, 1).contiguous()
    return contexts


def _stage(images, meshes, resolution):
    """positive, negative and latent of one stage: the meshes [(vertices, faces)] voxelized at `resolution`, with that
    resolution's features of the views in `images`."""
    if resolution not in images["contexts"]:
        raise ValueError(f"Direct3D-V3: the conditioning holds no image features for a {resolution} stage, as its first stage ran at a higher resolution.")
    device = comfy.model_management.get_torch_device()
    contexts = images["contexts"][resolution]
    coords, frames, sdfs, view_weights = [], [], [], []
    for vertices, faces in meshes:
        c, center, scale = _mesh_patches(vertices, faces, resolution)
        faces = faces[vertices.isfinite().all(1)[faces].all(1)]
        vertices = ((vertices - center) * (scale / 2) + 0.5) * (resolution - 1)
        sdf = _mesh_sdf(vertices, faces, c, resolution) if c.shape[0] else torch.zeros(0, PATCH ** 3, device=device)
        if images["views"]:
            view_weights.append(_view_weights(_patch_normals(sdf, c, resolution), images["views"]).cpu())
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
    positive = node_helpers.conditioning_set_values([[contexts[:, 0], {}]], {**extras, "direct3d_images": images})
    if images["views"]:
        positive = node_helpers.conditioning_set_values(positive, {"direct3d_view_context": contexts[:, 1:]})
    # The reference's negative is zeros_like(cond); the model skips the cross-attention of an all-zero context, so a single
    # zero token is the same negative without the memory.
    negative = node_helpers.conditioning_set_values([[contexts.new_zeros(contexts.shape[0], 1, contexts.shape[-1]), {}]], extras)
    return IO.NodeOutput(positive, negative, latent)


def _latent_meshes(samples):
    """The index of the mesh each latent row was sampled for: the rows cycle through the meshes, as in sampling."""
    rows, meshes = samples["samples"].shape[0], len(samples["direct3d_coord_counts"])
    if samples.get("batch_index", range(rows))[0] % meshes:
        raise ValueError(f"Direct3D-V3: {rows} latents were picked out of a batch of {meshes} meshes, so which mesh they belong to is lost. "
                         "Use the whole batch and pick from the result instead.")
    return [row % meshes for row in range(rows)]


def _decode(samples):
    """Surface Nets of every latent row in the frame of the mesh it came from: [(vertices, faces)] on the torch device."""
    if "direct3d_voxels" in samples:
        raise ValueError("This latent holds a Direct3D-V3 texture, not a shape; connect it to Direct3D-V3 Bake Texture.")
    resolution = samples["direct3d_resolution"]
    counts = samples["direct3d_coord_counts"]
    items = samples["direct3d_coords"].split(counts)
    device = comfy.model_management.get_torch_device()
    meshes = []
    for row, i in enumerate(_latent_meshes(samples)):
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
                IO.Combo.Input("resolution", options=[str(r) for r in STAGES], default="512",
                               tooltip="SDF grid of this stage; use the model of the same resolution. The images are also encoded for the later stages."),
                IO.Mesh.Input("mesh", tooltip="The coarse mesh in the orientation of the front image."),
                IO.Image.Input("front_image", tooltip="The front image, aligned with the mesh. Clay renders or normal-map images give the most surface detail; detail "
                                                    "that is only painted in a colour photo is mostly lost."),
                IO.Mask.Input("front_mask", optional=True, tooltip="Foreground mask, e.g. from Remove Background. Without one the whole image is the subject."),
            ] + _view_inputs("lit", "mesh"),
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip_vision, resolution, mesh, front_image, front_mask=None, **extra_views) -> IO.NodeOutput:
        resolution = int(resolution)
        views, images = _given_views(front_image, front_mask, extra_views)
        contexts = _encode_views(clip_vision, images, [r for r in STAGES if r >= resolution])
        device = comfy.model_management.get_torch_device()
        meshes = []
        for i in range(mesh.vertices.shape[0]):
            vertices, faces = get_mesh_batch_item(mesh, i)[:2]
            meshes.append((vertices.to(device, torch.float32), faces.to(device).long()))
        return _stage({"contexts": contexts, "views": views}, meshes, resolution)


class Direct3DV3UpsampleStage(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3UpsampleStage",
            display_name="Direct3D-V3 Upsample Stage",
            category="model/conditioning/direct3d_v3",
            description="Sets up the next stage of the cascade from the previous stage's sampled latent: decodes it and voxelizes it at the "
                        "higher resolution, with the image features of the first stage.",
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
        return _stage(images, meshes, int(resolution))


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


class Direct3DV3TextureConditioning(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3TextureConditioning",
            display_name="Direct3D-V3 Texture Conditioning",
            category="model/conditioning/direct3d_v3",
            description="Encodes the colour image and voxelizes the mesh's surface for the Direct3D-V3 1.1 albedo model, which predicts "
                        "the base colour of every surface voxel on a 1024 grid. Direct3D-V3 Bake Texture puts the result on the mesh's UVs.",
            inputs=[
                IO.ClipVision.Input("clip_vision", tooltip="DINOv3 ViT-H/16+."),
                IO.Mesh.Input("mesh", tooltip="The mesh to texture, in the orientation of the image, such as the decoded Direct3D-V3 mesh."),
                IO.Image.Input("front_image", tooltip="The colour image, aligned with the mesh: the original picture, not a normal map or clay render. "
                                                    "What it does not show comes out plain, which the extra views fix."),
                IO.Mask.Input("front_mask", optional=True, tooltip="Foreground mask, e.g. from Remove Background. Without one the whole image is the subject."),
            ] + _view_inputs("coloured", "colours"),
            outputs=[
                IO.Conditioning.Output(display_name="positive"),
                IO.Conditioning.Output(display_name="negative"),
                IO.Latent.Output(),
            ],
        )

    @classmethod
    def execute(cls, clip_vision, mesh, front_image, front_mask=None, **extra_views) -> IO.NodeOutput:
        views, images = _given_views(front_image, front_mask, extra_views)
        contexts = _encode_views(clip_vision, images, [TEXTURE_RESOLUTION], _prepare_texture_image)[TEXTURE_RESOLUTION]
        device = comfy.model_management.get_torch_device()
        _prepare_gpu_mesh_processing(device, TEXTURE_RESOLUTION ** 3 * 2 + _mesh_face_count(mesh) * 512)  # the dense grid and a chunk of candidates
        coords, voxels, frames, view_weights = [], [], [], []
        for i in range(mesh.vertices.shape[0]):
            vertices, faces = get_mesh_batch_item(mesh, i)[:2]
            vertices, faces = vertices.to(device, torch.float32), faces.to(device).long()
            c, v, center, scale = _texture_voxels(vertices, faces)
            if views:
                weights = torch.zeros(len(views), v.shape[0])
                if v.shape[0]:
                    faces = faces[vertices.isfinite().all(1)[faces].all(1)]
                    normals = _voxel_normals(((vertices - center) * (scale / 2) + 0.5) * TEXTURE_RESOLUTION, faces, c, v)
                    weights = _view_weights(normals, views, _view_visibility(_voxel_coords(c, v), views)).cpu()
                view_weights.append(weights)
            coords.append(c.cpu())
            voxels.append(v.cpu())
            frames.append({"center": center.cpu(), "scale": scale})
        counts = [v.shape[0] for v in voxels]
        extras = {"direct3d_coords": torch.cat(coords), "direct3d_coord_counts": [c.shape[0] for c in coords], "direct3d_resolution": TEXTURE_RESOLUTION,
                  "direct3d_voxels": torch.cat(voxels), "direct3d_voxel_counts": counts}
        if views:
            extras.update({"direct3d_view_weights": torch.cat(view_weights, 1), "direct3d_view_turns": [VIEWS[side][0] for side in views]})
        latent = {"samples": torch.zeros(len(counts), 3, max(counts), 1), "direct3d_frames": frames, **extras}
        positive = node_helpers.conditioning_set_values([[contexts[:, 0], {}]], extras)
        if views:
            positive = node_helpers.conditioning_set_values(positive, {"direct3d_view_context": contexts[:, 1:]})
        negative = node_helpers.conditioning_set_values([[contexts.new_zeros(contexts.shape[0], 1, contexts.shape[-1]), {}]], extras)
        return IO.NodeOutput(positive, negative, latent)


class Direct3DV3BakeTexture(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Direct3DV3BakeTexture",
            display_name="Direct3D-V3 Bake Texture",
            category="model/latent/direct3d_v3",
            description="Bakes the sampled albedo onto the mesh's UV layout; it does not unwrap, so connect a UV unwrap node upstream. "
                        "Feed the base colour to Apply Texture To Mesh with the same mesh.",
            inputs=[
                IO.Latent.Input("samples", tooltip="The albedo model's sampled latent."),
                IO.Mesh.Input("mesh", tooltip="The mesh given to Direct3D-V3 Texture Conditioning, or one in the same place, with UVs."),
                IO.Int.Input("texture_size", display_name="resolution", default=2048, min=64, max=8192, tooltip="Square texture resolution."),
            ],
            outputs=[IO.Image.Output(display_name="base_color")],
        )

    @classmethod
    def execute(cls, samples, mesh, texture_size) -> IO.NodeOutput:
        if mesh.uvs is None:
            raise ValueError("Direct3D-V3 Bake Texture: the mesh has no UVs; connect a UV unwrap node before it.")
        if "direct3d_voxels" not in samples:
            raise ValueError("Direct3D-V3 Bake Texture needs the sampled latent of Direct3D-V3 Texture Conditioning.")
        _prepare_gpu_mesh_processing(comfy.model_management.get_torch_device(), max(texture_size * texture_size, _mesh_face_count(mesh)) * 512)
        counts = samples["direct3d_voxel_counts"]
        items = samples["direct3d_coords"].split(samples["direct3d_coord_counts"])
        indices = samples["direct3d_voxels"].split(counts)
        images = []
        for row, i in enumerate(_latent_meshes(samples)):
            frame = samples["direct3d_frames"][i]
            voxels = _voxel_coords(items[i], indices[i])
            colors = ((samples["samples"][row, :, :counts[i], 0].transpose(0, 1).float() + 1) / 2).clamp(0, 1)
            vertices, faces = get_mesh_batch_item(mesh, row % mesh.vertices.shape[0])[:2]
            if voxels.shape[0] == 0 or faces.shape[0] == 0:
                logging.warning(f"Direct3D-V3 Bake Texture: skipping mesh {i}, which has no surface.")
                images.append(torch.zeros(texture_size, texture_size, 3))
                continue
            uvs = mesh.uvs[row % mesh.vertices.shape[0], :vertices.shape[0]]
            # the bake's voxel i spans [-0.5 + i / resolution, -0.5 + (i + 1) / resolution]: the normalized position u
            texture = bake_texture_from_voxel_fn((vertices - frame["center"].to(vertices.device)) * (frame["scale"] / 2), faces, voxels, colors,
                                                 resolution=samples["direct3d_resolution"], texture_size=texture_size, uvs=uvs)[3]
            images.append(texture.float().clamp(0, 1).cpu())
        return IO.NodeOutput(torch.stack(images))


class Direct3DV3Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [
            Direct3DV3Conditioning,
            Direct3DV3UpsampleStage,
            Direct3DV3Decode,
            Direct3DV3TextureConditioning,
            Direct3DV3BakeTexture,
        ]


async def comfy_entrypoint() -> Direct3DV3Extension:
    return Direct3DV3Extension()
