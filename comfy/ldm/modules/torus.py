from typing import NamedTuple

import torch

import comfy.quant_ops


class TorusLayout(NamedTuple):
    n: int  # sequence length
    grids: list  # (start, frames) of the target, then of every grid that wraps with it
    texts: list  # (start, end) of keys that move with each query block
    grid: tuple  # target (frames, h, w)
    wrap: tuple  # (wrap_y, wrap_x)
    rope: tuple  # from torus_rope
    split_half: bool
    q_start: int  # first query row when the queries are part of the sequence


def torus_layout(n, grids, texts, grid, wrap, pe, split_half=False, q_start=0):
    # pe: (h * w, pairs, 2, 2) rope of the target's first frame
    return TorusLayout(n, grids, texts, grid, wrap, torus_rope(pe, grid[1], grid[2]), split_half, q_start)


def torus_refs(start, shapes, size):
    # grids of the target's size among references laid out from start
    grids = []
    for h, w in shapes:
        if (h, w) == size:
            grids.append((start, 1))
        start += h * w
    return grids


def torus_match(layouts, q_len, k_len):
    # the layout whose sequence this call covers, if any
    for layout in layouts:
        if layout.n == k_len and layout.q_start + q_len <= k_len:
            return layout
    return None


def torus_rope(pe, h, w):
    # rotations by -h..h rows and -w..w columns, from the grid's own rope
    def shifts(line, n):
        r = line @ line[0].transpose(-1, -2)
        r = torch.cat((r, r[-1:] @ r[min(1, n - 1)]))  # R(n) = R(n - 1) R(1)
        return torch.cat((r[1:].flip(0).transpose(-1, -2), r))
    grid = pe.float().unflatten(0, (h, w))
    return shifts(grid[:, 0], h), shifts(grid[0], w)


def _torus_blocks(n, wrap, layer):
    # ~16-cell query blocks along one axis, each with the start of its centred key window
    if not wrap:
        return 0, [(0, n, 0)]
    blocks = min(n, max(2, n // 16))
    size = n // blocks
    phase = int(layer * 0.618034 * size) % size  # golden ratio steps move the block edges between layers
    edges = [j * n // blocks for j in range(blocks + 1)]
    return phase, [(a, b, (a + b) // 2 + phase - n // 2) for a, b in zip(edges[:-1], edges[1:])]


def _torus_regions(n, s):
    # cells with the period multiple that moves them into the window [s, s + n)
    regions = ((0, s, 1), (s, n, 0)) if s >= 0 else ((0, s + n, 0), (s + n, n, -1))
    return [r for r in regions if r[0] < r[1]]


def _torus_moved(old, new):
    # cells whose period multiple changed
    return [(max(a0, b0), min(a1, b1), m) for a0, a1, o in old for b0, b1, m in new if o != m and max(a0, b0) < min(a1, b1)]


def torus_attention(q, k, v, layout, attend, layer, mask=None):
    # each query block sees the grids wrapped around it and the text shifted with it; moved keys are re-roped by rotation
    grids, texts, (_, h, w), (wrap_y, wrap_x), (ty, tx) = layout.grids, layout.texts, layout.grid, layout.wrap, layout.rope
    # in place: outputs sized by the moved regions would give every layer its own allocation pattern
    rope1_ = comfy.quant_ops.ck.apply_rope_split_half1_ if layout.split_half else comfy.quant_ops.ck.apply_rope1_
    B, H, _, D = q.shape
    t = q.shape[2] // (h * w)
    r = 2 * ty.shape[-3]  # partial rope rotates the first r channels
    phase_y, blocks_y = _torus_blocks(h, wrap_y, layer)
    phase_x, blocks_x = _torus_blocks(w, wrap_x, layer)
    mask_rows = mask is not None and mask.shape[-2] != 1
    if mask_rows:
        mask = mask.unflatten(-2, (t, h, w)).roll((-phase_y, -phase_x), dims=(-3, -2))
    # rotations for period multiples -1..1 and for each block's shift
    wrap_pe = (ty[::h, None] @ tx[None, ::w])[:, :, None, None, None]
    shift_pe = (torch.stack([ty[s + h] for _, _, s in blocks_y])[:, None] @ torch.stack([tx[s + w] for _, _, s in blocks_x])[None])[:, :, None, None, None]

    # roll so no block crosses the edge; rolled-over queries move one period
    qg = q.unflatten(2, (t, h, w)).roll((-phase_y, -phase_x), dims=(3, 4)).flatten(0, 2)
    if phase_y:
        rope1_(qg[:, h - phase_y:, :, :r], wrap_pe[2, 1])
    if phase_x:
        rope1_(qg[:, :, w - phase_x:, :r], wrap_pe[1, 2])

    pk = k.flatten(0, 1)
    kw = pk.clone()
    grid_keys = [(kw[:, s:s + f * h * w].unflatten(1, (f, h, w)), pk[:, s:s + f * h * w].unflatten(1, (f, h, w))) for s, f in grids]

    out = q.new_empty(B, t, h, w, H * D)
    rows, cols = [(0, h, 0)], [(0, w, 0)]
    for jy, (y0, y1, sy) in enumerate(blocks_y):
        order = list(enumerate(blocks_x))
        # snake order: only keys crossing a window edge are rewritten
        for jx, (x0, x1, sx) in (order if jy % 2 == 0 else order[::-1]):
            new_rows, new_cols = _torus_regions(h, sy), _torus_regions(w, sx)
            for (r0, r1, my), (c0, c1, mx) in [(a, b) for a in _torus_moved(rows, new_rows) for b in new_cols] + [(a, b) for a in new_rows for b in _torus_moved(cols, new_cols)]:
                for dst, src in grid_keys:
                    for f in range(dst.shape[1]):
                        rope1_(dst[:, f, r0:r1, c0:c1, :r].copy_(src[:, f, r0:r1, c0:c1, :r]), wrap_pe[my + 1, mx + 1])
            rows, cols = new_rows, new_cols
            for a, b in texts:
                rope1_(kw[:, None, a:b, :r].copy_(pk[:, None, a:b, :r]), shift_pe[jy, jx])
            qb = qg[:, y0:y1, x0:x1].reshape(B, H, -1, D)
            mb = mask[..., y0:y1, x0:x1, :].flatten(-4, -2) if mask_rows else mask
            # full precision: a quantizing backend would requantize all of K and V per block
            out[:, :, y0:y1, x0:x1] = attend(qb, kw.view(B, H, -1, D), v, H, mask=mb, skip_reshape=True, low_precision_attention=False).unflatten(1, (t, y1 - y0, x1 - x0))
    return out.roll((phase_y, phase_x), dims=(2, 3)).flatten(1, 3)


def torus_joint_attention(attend, plain, layout, q, k, v, heads, mask=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
    # grid queries wrap through attend, the rest go through plain
    (_, h, w), q_start = layout.grid, layout.q_start
    if not skip_reshape:
        q, k, v = (t.unflatten(2, (heads, -1)).transpose(1, 2) for t in (q, k, v))
    n = q.shape[2]
    spans = sorted((a - q_start, a - q_start + f * h * w) for a, f in layout.grids if a >= q_start and a + f * h * w <= q_start + n)
    # a mask with a row per query is split like the queries
    rows = lambda parts: torch.cat([mask[..., a:b, :] for a, b in parts], dim=-2) if mask is not None and mask.shape[-2] != 1 else mask
    out = torus_attention(torch.cat([q[:, :, a:b] for a, b in spans], dim=2), k, v, layout, attend, kwargs["transformer_options"].get("block_index", 0), mask=rows(spans))
    gaps = [(a, b) for a, b in zip([0] + [b for _, b in spans], [a for a, _ in spans] + [n]) if a < b]
    if gaps:
        options = {key: value for key, value in kwargs["transformer_options"].items() if key != "torus"}
        rest = plain(torch.cat([q[:, :, a:b] for a, b in gaps], dim=2), k, v, heads, mask=rows(gaps), skip_reshape=True, **{**kwargs, "transformer_options": options})
        pieces = dict(zip([a for a, _ in spans], out.split([b - a for a, b in spans], dim=1)))
        pieces.update(zip([a for a, _ in gaps], rest.split([b - a for a, b in gaps], dim=1)))
        out = torch.cat([pieces[a] for a in sorted(pieces)], dim=1)
    return out.unflatten(2, (heads, -1)).transpose(1, 2) if skip_output_reshape else out
