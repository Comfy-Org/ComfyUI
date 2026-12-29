"""SDForcer texture guide (the paper's texture observations): the surface voxels of the shape that the trusted
pixels of the input view see first (optionally with the surface layer just behind them), with the input view's
materials, encoded into the texture latent cells (SDForcer's observation.py / dda.py). Voxels live at `resolution`^3
in the [-0.5, 0.5]^3 model frame of the Pixal3D token grid, cameras are the proj_pack cameras of the Pixal3D
conditioning."""
import math
import torch
import torch.nn.functional as F
from comfy.ldm.trellis2.model import _PROJ_GRID_ROTATION, _project_points_to_image

IMAGE_RESOLUTION = 1024  # material maps and trusted mask; the DDA traces a rays x rays grid per pixel


def _segment_arange(counts):
    # (owner, local index) for counts[i] items per owner
    owner = torch.repeat_interleave(torch.arange(counts.shape[0], device=counts.device), counts)
    start = torch.cumsum(counts, 0) - counts
    return owner, torch.arange(owner.shape[0], device=counts.device) - start[owner]


def _chunks(cost, budget=1 << 22):
    cs = torch.cumsum(cost, 0)
    total = int(cs[-1]) if cs.numel() else 0
    cuts = torch.searchsorted(cs, torch.arange(budget, max(total, budget), budget, device=cs.device, dtype=cs.dtype)).tolist()
    bounds = sorted(set([0, cost.shape[0]] + cuts))
    return [slice(a, b) for a, b in zip(bounds[:-1], bounds[1:])]


def _lerp(a, b, t, va, vb):
    # o_voxel's lerp: value at a when the edge is flat in the scan axis
    da = b - a
    alpha = torch.where(da == 0, 0.0, (t - a) / torch.where(da == 0, 1.0, da)).unsqueeze(-1)
    return (1 - alpha) * va + alpha * vb


def _grid_crossings(tri, ax2, res):
    # Voxels whose +ax0/+ax1 grid edge parallel to ax2 a triangle crosses, scan-line order as in o_voxel.
    ax0, ax1 = (ax2 + 1) % 3, (ax2 + 2) % 3
    t = tri[:, :, [ax0, ax1, ax2]]
    t = t.gather(1, t[:, :, 1].argsort(dim=1, stable=True).unsqueeze(-1).expand(-1, -1, 3))
    start, mid, end = t[:, :, 1].trunc().long().clamp(0, res - 1).unbind(1)
    tid, k = _segment_arange(end - start)
    y_idx = start[tid] + k
    y = (y_idx + 1).to(tri.dtype)
    t0, t1, t2 = t[tid, 0], t[tid, 1], t[tid, 2]
    upper = (y_idx < mid[tid]).unsqueeze(-1)
    a = torch.where(upper, t0, t2)
    b = torch.where(upper, t2, t0)
    t3 = _lerp(a[:, 1], t1[:, 1], y, a[:, [0, 2]], t1[:, [0, 2]])
    t4 = _lerp(a[:, 1], b[:, 1], y, a[:, [0, 2]], b[:, [0, 2]])
    swap = (t3[:, 0] > t4[:, 0]).unsqueeze(-1)
    t3, t4 = torch.where(swap, t4, t3), torch.where(swap, t3, t4)
    line_start = t3[:, 0].trunc().long().clamp(0, res - 1)
    line_end = t4[:, 0].trunc().long().clamp(0, res - 1)
    rid, k = _segment_arange((line_end - line_start).clamp(min=0))
    x_idx = line_start[rid] + k
    z_idx = _lerp(t3[rid, 0], t4[rid, 0], (x_idx + 1).to(tri.dtype), t3[rid, 1:], t4[rid, 1:])[:, 0].trunc().long()
    keep = (z_idx >= 0) & (z_idx < res)
    voxel = torch.empty(int(keep.sum()), 3, dtype=torch.long, device=tri.device)
    voxel[:, ax0], voxel[:, ax1], voxel[:, ax2] = x_idx[keep], y_idx[rid[keep]], z_idx[keep]
    return voxel


def surface_voxels(vertices, faces, res):
    """Voxels [V, 3] of o_voxel's flexible dual grid of a mesh inside [-0.5, 0.5]^3 (mesh_to_flexible_dual_grid): the
    four voxels around every grid edge a triangle crosses, sorted by linear key."""
    tri = ((vertices.double() + 0.5) * res)[faces.long()]
    span = tri.amax(1).trunc() - tri.amin(1).trunc() + 2
    keys = [torch.zeros(0, dtype=torch.long, device=vertices.device)]
    for c in _chunks((span[:, 0] * span[:, 1] + span[:, 1] * span[:, 2] + span[:, 2] * span[:, 0]).long()):
        for ax in range(3):
            voxel = _grid_crossings(tri[c], ax, res)
            corner = torch.zeros(4, 3, dtype=torch.long, device=voxel.device)
            corner[[1, 3], (ax + 1) % 3] = 1
            corner[[2, 3], (ax + 2) % 3] = 1
            voxel = (voxel.unsqueeze(1) + corner).reshape(-1, 3)
            keys.append(torch.unique((voxel[:, 0] * res + voxel[:, 1]) * res + voxel[:, 2]))
    keys = torch.unique(torch.cat(keys))
    return torch.stack([keys // (res * res), keys // res % res, keys % res], dim=-1)


def voxel_camera(transform_matrix, mesh_scale):
    """Camera-to-voxel rotation and eye (float64) of a Pixal3D camera: voxel v sits at rot(v) / mesh_scale in its world."""
    rot = _PROJ_GRID_ROTATION.to(transform_matrix.device, torch.float64)
    T = transform_matrix.double()
    return rot.T @ T[:3, :3], (rot.T @ T[:3, 3]) * float(mesh_scale)


def _first_hit_cells(bits, origin, directions, res):
    """Per-pixel DDA through the occupancy bitset of the [-0.5, 0.5]^3 grid (float64, the tie rules of SDForcer's numba
    kernel): the first occupied cell of each ray, -1 where none."""
    slab_eps, tie_eps = 1e-14, 1e-12
    cell = 1.0 / res
    d = directions
    o = origin.expand_as(d)
    flat = d.abs() < slab_eps
    safe_d = torch.where(flat, torch.ones_like(d), d)
    t1, t2 = (-0.5 - o) / safe_d, (0.5 - o) / safe_d
    lo = torch.where(flat, -math.inf, torch.minimum(t1, t2))
    hi = torch.where(flat, math.inf, torch.maximum(t1, t2))
    t_entry, t_exit = lo.amax(1), hi.amin(1)
    valid = ~flat.all(1) & ~(flat & ((o < -0.5) | (o > 0.5))).any(1) & (t_entry <= t_exit) & (t_exit >= 0)
    t_start = t_entry.clamp(min=0)
    point = o + (t_start + torch.clamp(t_start.abs() * 1e-12, min=1e-12))[:, None] * d
    current = ((point + 0.5) / cell).floor().long().clamp(0, res - 1)
    step = torch.where(d > slab_eps, 1, torch.where(d < -slab_eps, -1, 0))
    boundary = -0.5 + (current + (step > 0).long()).double() * cell
    t_max = torch.where(step != 0, (boundary - o) / safe_d, math.inf)
    t_delta = torch.where(step != 0, cell / safe_d.abs(), math.inf)

    owners = torch.full((d.shape[0], 3), -1, dtype=torch.long, device=d.device)
    active = torch.nonzero(valid).flatten()
    cur, tm, td, st, tx = current[active], t_max[active], t_delta[active], step[active], t_exit[active]
    for _ in range(3 * res + 3):
        if active.numel() == 0:
            break
        key = (cur[:, 0] * res + cur[:, 1]) * res + cur[:, 2]
        hit = ((bits[key >> 3].long() >> (key & 7)) & 1).bool()
        owners[active[hit]] = cur[hit]
        next_t = tm.amin(1)
        leave = ~torch.isfinite(next_t) | (next_t > tx + tie_eps)
        # step every axis crossed at the same ray parameter (edge / corner ties)
        crossed = (tm - next_t[:, None]).abs() <= (tie_eps * next_t.abs().clamp(min=1.0))[:, None]
        cur = cur + st * crossed
        tm = torch.where(crossed, tm + td, tm)
        keep = ~hit & ~leave & ~((cur < 0) | (cur >= res)).any(1)
        active, cur, tm, td, st, tx = active[keep], cur[keep], tm[keep], td[keep], st[keep], tx[keep]
    return owners


def _depth_edge(depth, rtol, window=3):
    # relative depth discontinuity in a window x window neighbourhood, missing neighbours ignored
    local_max = F.max_pool2d(depth.nan_to_num(-math.inf)[None, None], window, 1, window // 2)[0, 0]
    local_min = -F.max_pool2d((-depth).nan_to_num(-math.inf)[None, None], window, 1, window // 2)[0, 0]
    return ((local_max - local_min) / depth).nan_to_num(nan=0.0, posinf=0.0, neginf=0.0) > rtol


def visible_voxels(coords, res, transform_matrix, camera_angle_x, mesh_scale, trusted, depth_edge_rtol=0.04, rays=1, shell=0):
    """[V] bool over voxel coords [V, 3] (sorted by linear key): owned by a trusted pixel [1024, 1024] whose ray hits
    them first, away from depth discontinuities. rays x rays rays per pixel find the voxels smaller than a pixel.
    shell > 0 adds every voxel within shell voxels of the depth range of the first hits around its pixel: the whole
    surface shell under the image, not only the cells the rays enter first. The range reaches at most shell voxels
    behind the nearest first hit, so a surface hidden behind a step smaller than the depth edges stays out."""
    device = coords.device
    keys = (coords[:, 0] * res + coords[:, 1]) * res + coords[:, 2]
    bits = torch.zeros((res ** 3 + 7) // 8, dtype=torch.uint8, device=device)
    bits.index_put_((keys >> 3,), (1 << (keys & 7)).to(torch.uint8), accumulate=True)

    rotation, eye = voxel_camera(transform_matrix.to(device), mesh_scale)
    size = IMAGE_RESOLUTION * rays
    focal = 16.0 / math.tan(float(camera_angle_x) / 2.0) * size / 32.0
    ys, xs = torch.nonzero(trusted.repeat_interleave(rays, 0).repeat_interleave(rays, 1), as_tuple=True)
    owners = []
    for y, x in zip(ys.split(1 << 21), xs.split(1 << 21)):  # the DDA holds ~600 bytes per ray
        directions = torch.stack([(x.double() + 0.5 - size / 2) / focal, -(y.double() + 0.5 - size / 2) / focal,
                                  torch.full_like(x, -1, dtype=torch.float64)], dim=-1)
        owners.append(_first_hit_cells(bits, eye, directions @ rotation.T, res))
    owners = torch.cat(owners)
    del bits
    hit = owners[:, 0] >= 0
    # depth edges are found per ray, before the owner cells are deduplicated, over the width of 3 pixels
    depth = torch.full((size, size), math.nan, dtype=torch.float32, device=device)
    centres = (owners[hit].double() + 0.5) / res - 0.5
    depth[ys[hit], xs[hit]] = ((centres - eye) @ -rotation[:, 2]).float()
    edge = _depth_edge(depth, depth_edge_rtol, 2 * round((3 * rays - 1) / 2) + 1)
    kept = owners[hit][~edge[ys[hit], xs[hit]]]
    visible = torch.zeros(coords.shape[0], dtype=torch.bool, device=device)
    visible[torch.searchsorted(keys, (kept[:, 0] * res + kept[:, 1]) * res + kept[:, 2])] = True
    if shell > 0:
        cam = ((coords.double() + 0.5) / res - 0.5 - eye) @ rotation
        z = -cam[:, 2]
        px = (cam[:, 0] / z * focal + size / 2).floor().long()
        py = (-cam[:, 1] / z * focal + size / 2).floor().long()
        inside = (px >= 0) & (px < size) & (py >= 0) & (py < size)
        pix = py.clamp(0, size - 1) * size + px.clamp(0, size - 1)
        hi = F.max_pool2d(depth.nan_to_num(-math.inf)[None, None], 3, 1, 1).view(-1)[pix]
        lo = -F.max_pool2d((-depth).nan_to_num(-math.inf)[None, None], 3, 1, 1).view(-1)[pix]
        surface = (~depth.isnan() & ~edge).view(-1)[pix]
        visible |= inside & surface & (z >= lo - shell / res) & (z <= torch.minimum(hi, lo + shell / res) + shell / res)
    return visible


def sample_view(coords, res, transform_matrix, camera_angle_x, mesh_scale, image):
    """Bilinear samples [V, C] of an image [C, 1024, 1024] at the projections of voxel centres [V, 3]."""
    v = (coords.float() + 0.5) / res - 0.5
    world = v @ _PROJ_GRID_ROTATION.to(v.device).T / float(mesh_scale)
    uv, _, _ = _project_points_to_image(world[None], transform_matrix[None].to(v.device), camera_angle_x.reshape(1).to(v.device), IMAGE_RESOLUTION)
    grid = (uv / IMAGE_RESOLUTION * 2 - 1).view(1, -1, 1, 2)
    return F.grid_sample(image[None].to(v.device, torch.float32), grid, mode="bilinear", padding_mode="border", align_corners=False)[0, :, :, 0].T


def boundary_distance(active, seen):
    """Six-neighbour steps from each active cell of a dense grid to the nearest unseen active cell; 127 for cells of
    fully seen components."""
    distance = torch.full(active.shape, -1, dtype=torch.int16, device=active.device)
    frontier = active & ~seen
    distance[frontier] = 0
    step = 0
    while bool(frontier.any()):
        grown = torch.zeros_like(frontier)
        grown[1:] |= frontier[:-1]
        grown[:-1] |= frontier[1:]
        grown[:, 1:] |= frontier[:, :-1]
        grown[:, :-1] |= frontier[:, 1:]
        grown[:, :, 1:] |= frontier[:, :, :-1]
        grown[:, :, :-1] |= frontier[:, :, 1:]
        frontier = grown & active & (distance < 0)
        step += 1
        distance[frontier] = step
    distance[active & (distance < 0)] = 127
    return distance


def guide_channels(latent_feats, latent_coords, voxels, visible, token_coords, res, latent_res, dist_norm=8.0):
    """[N, 34] guide of the texture tokens token_coords [N, 3] (latent_res^3) from the surface voxels [V, 3]
    (res^3) and their visibility: the encoded latent of the visible voxels (latent_feats [M, 32] at latent_coords [M, 3],
    normalized like the texture latent), the seen fraction of each cell's surface voxels and its boundary distance /
    dist_norm, clamped to 1; zero for unseen tokens."""
    R = latent_res
    cell_keys = lambda c: (c[:, 0].long() * R + c[:, 1]) * R + c[:, 2]
    keys = cell_keys(voxels // (res // R))
    all_counts = torch.bincount(keys, minlength=R ** 3)
    seen_counts = torch.bincount(keys[visible], minlength=R ** 3)
    dist = boundary_distance((all_counts > 0).view(R, R, R), (seen_counts > 0).view(R, R, R)).view(-1)

    token_keys, order = torch.sort(cell_keys(token_coords))
    latent_keys = cell_keys(latent_coords)
    pos = torch.searchsorted(token_keys, latent_keys).clamp(max=token_keys.shape[0] - 1)
    match = token_keys[pos] == latent_keys
    rows, cells = order[pos[match]], latent_keys[match]
    out = torch.zeros(token_coords.shape[0], latent_feats.shape[1] + 2, device=latent_feats.device)
    out[rows, :latent_feats.shape[1]] = latent_feats[match].float()
    # upstream stores the fraction as float16
    out[rows, -2] = (seen_counts[cells].float() / all_counts[cells].clamp(min=1).float()).half().float()
    out[rows, -1] = (dist[cells].float() / dist_norm).clamp(max=1.0)
    return out

