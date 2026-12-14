"""MiniMax H3 audio-video DiT.

Single-stream packed-token transformer denoising video (24ch, patch 1x2x2) and
stereo audio (32ch, 40 Hz) latents jointly, conditioned on Qwen3-VL layer-50 hidden states.
The packed sequence is:
[text | cond rows | audio | video] for t2va/fl2va
[text | reference blocks | audio | video] for ref2va

MiniMaxH3ImageModel is the same stack without the audio stream: [text | reference images | target image].

Timestep domain: the model receives the *video* sigma from the sampler and
derives per-token timesteps t = 1 - sigma internally; the audio stream runs on
its own shifted schedule (sigma_shift video 12.0 / audio 3.0), mapped from the
video sigma in closed form. The sampler carries the audio latent scaled onto the
video schedule (ModelSamplingAV); forward() undoes that scale and converts the
velocity back, so _forward only ever sees the stream's own latent.
"""

import bisect
import contextlib
import functools
import itertools
import math

import torch
import torch.nn as nn

import comfy.ldm.common_dit
import comfy.memory_management
import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.patcher_extension
import comfy.quant_ops
from comfy.ldm.modules.attention import ComfyAttention, AttentionTensorContainer, optimized_attention
from comfy.ldm.wan.model_animate2 import quantize_cache

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
# token count above which the DiTBlock MLP runs in two halves
MLP_CHUNK_TOKENS = 8192


def time_shift_sigma(sigma, from_shift, to_shift):
    # invert sigma = s*b/(1+(s-1)*b) to the base grid, re-apply the other shift
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def pdd_grid(n, flow_shift):
    # the video PDD head banks are distilled on the uniform base grid under the stream's flow shift
    return [time_shift_sigma(k / n, 1.0, flow_shift) for k in range(n, -1, -1)]


def patchify_video(latent, patch_size=(1, 2, 2)):
    # [B, C, T, H, W] -> [B*t*h*w, C*pt*ph*pw]
    b, c, t_full, h_full, w_full = latent.shape
    pt, ph, pw = patch_size
    t, h, w = t_full // pt, h_full // ph, w_full // pw
    x = latent.reshape(b, c, t, pt, h, ph, w, pw)
    x = torch.einsum("nctrhpwq->nthwcrpq", x)
    return x.reshape(b * t * h * w, c * pt * ph * pw)


def unpatchify_video(rows, t, h, w, c=24, patch_size=(1, 2, 2)):
    pt, ph, pw = patch_size
    x = rows.reshape(-1, t, h, w, c, pt, ph, pw)
    x = torch.einsum("nthwcrpq->nctrhpwq", x)
    return x.reshape(-1, c, t * pt, h * ph, w * pw)


def pack_audio(latent):
    # [B, C=32, ch=2, T] -> [ch*T, 32] channel-major (ch0 t0..T-1, ch1 t0..T-1)
    b, c, ch, t = latent.shape
    return latent[0].permute(1, 2, 0).reshape(ch * t, c)


def unpack_audio(rows, ch=2):
    t = rows.shape[0] // ch
    return rows.reshape(ch, t, rows.shape[-1]).permute(2, 0, 1).unsqueeze(0)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    # linspace((1 - ratio) / 2, (1 + ratio) / 2, dim // patch, endpoint=False) * 32
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def mask_row_values(mask, latent_t, lat_h, lat_w):
    # [T, H, W] denoise mask (1 = generate) -> per-2x2-patch-row float in [0, 1],
    # None when every row fully generates
    m = torch.nn.functional.pad(mask, (0, lat_w - mask.shape[-1], 0, lat_h - mask.shape[-2]), mode="replicate")
    m = m.reshape(latent_t, lat_h // 2, 2, lat_w // 2, 2).amax(dim=(2, 4))
    values = m.reshape(-1)
    if bool((values >= 1.0 - 1e-3).all()):
        return None
    return values


def _frame_grid(h, w):
    # area-normalized (h, w) coordinates of one latent frame's 2x2-patch rows
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_starts(n):
    # exclusive cumsum of the latent time spans
    return list(itertools.accumulate(_video_t_spans(n)[:-1], initial=0.0))


def _video_t_grid(n, origin):
    return float(origin) + torch.tensor(_video_t_starts(n), dtype=torch.float64)


def _ref_t_span(blk):
    # time-axis span a reference block occupies ahead of the target streams
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


def _audio_grid(cursor, t, w_low, w_high):
    # channel-major stereo rows: t advances per latent frame, w pinned to the grid extremes per stereo channel, h stays 0
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


class TimeEmbedder(nn.Module):
    def __init__(self, freq_dim, hidden, out, dtype=None, device=None, operations=None):
        super().__init__()
        self.freq_dim = freq_dim
        self.proj_in = operations.Linear(freq_dim, hidden, bias=True, dtype=dtype, device=device)
        self.proj_out = operations.Linear(hidden, out, bias=True, dtype=dtype, device=device)

    def forward(self, t):
        # t: [M] in [0, 1]; fp32 throughout, cos before sin
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
        args = t.to(torch.float32)[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.proj_out(nn.functional.silu(self.proj_in(emb)))


def rope_rotation_table(angles, dtype):
    """[S, rot_dim] pair angles -> [1, S, 1, rot_dim/2, 2, 2] rotation matrices."""
    half = angles.shape[-1] // 2
    ang = angles[:, :half]  # duplicated halves: [:, :half] == [:, half:]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, half, 2, 2)
    return table.to(dtype)


class Attention(nn.Module):
    def __init__(self, hidden, heads, head_dim, eps, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.heads = heads
        self.head_dim = head_dim
        inner = heads * head_dim
        self.qkv_proj = operations.Linear(hidden, inner * 3, bias=False, dtype=dtype, device=device)
        self.q_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.k_norm = operations.RMSNorm(head_dim, eps=eps, dtype=dtype, device=device)
        self.out_proj = operations.Linear(inner, hidden, bias=False, dtype=dtype, device=device)
        self.to_gate_compress = None
        if gate_compress:
            # VSA gate, unused by the dense forward; consumed by sparse attention patches
            self.to_gate_compress = operations.Linear(hidden, inner, bias=False, dtype=dtype, device=device)

    def forward(self, x, rope_freqs=None, transformer_options={}):
        s = x.shape[0]
        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        v = v.view(s, self.heads, self.head_dim)
        if rope_freqs is not None:
            # fused per-head RMSNorm + partial split-half rope, in place on the qkv buffer
            q = q.view(1, s, self.heads, self.head_dim)
            k = k.view(1, s, self.heads, self.head_dim)
            qw = comfy.model_management.cast_to(self.q_norm.weight, device=x.device)
            kw = comfy.model_management.cast_to(self.k_norm.weight, device=x.device)
            rot = rope_freqs.shape[-3] * 2
            if comfy.model_management.in_training:
                q, k = comfy.quant_ops.ck.rms_rope_split_half(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            else:
                comfy.quant_ops.ck.rms_rope_split_half_(
                    q, k, rope_freqs, qw, kw, epsilon=self.q_norm.eps, rot_dim=rot)
            q = q[0]
            k = k[0]
        else:
            q = self.q_norm(q.view(s, self.heads, self.head_dim))
            k = self.k_norm(k.view(s, self.heads, self.head_dim))

        q = AttentionTensorContainer(q.transpose(0, 1).unsqueeze(0))
        k = AttentionTensorContainer(k.transpose(0, 1).unsqueeze(0))
        v = AttentionTensorContainer(v.transpose(0, 1).unsqueeze(0))
        out = optimized_attention(q, k, v, self.heads, preferred_attention=self.comfy_attention, mask=None, skip_reshape=True, transformer_options=transformer_options)
        return self.out_proj(out.squeeze(0))


class MLP(nn.Module):
    def __init__(self, hidden, ffn, dtype=None, device=None, operations=None):
        super().__init__()
        self.fc1 = operations.Linear(hidden, ffn * 2, bias=False, dtype=dtype, device=device)
        self.fc2 = operations.Linear(ffn, hidden, bias=False, dtype=dtype, device=device)

    def forward(self, x):
        return comfy.ops.linear_input_act(self.fc2, self.fc1(x), "swiglu")


class AdalnProj(nn.Module):
    def __init__(self, t_dim, hidden, expand, modalities, apply_silu=True,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.expand = expand
        self.modalities = modalities
        self.hidden = hidden
        self.apply_silu = apply_silu
        self.linear = operations.Linear(t_dim, expand * hidden * modalities, bias=True, dtype=dtype, device=device)

    def forward(self, t_emb):
        # [M, t_dim] -> expand tensors of [M*modalities, hidden]
        x = self.linear(nn.functional.silu(t_emb) if self.apply_silu else t_emb)
        x = x.view(x.shape[0] * self.modalities, self.expand * self.hidden)
        return x.chunk(self.expand, dim=-1)


# adaln modality tag per packed segment kind (text 1, visual 0, audio 2); mod rows are timestep * 3 + tag
SEG_TAG = {"text": 1, "video": 0, "audio": 2, "cond": 0, "ref_img": 0, "cond_audio": 2, "ref_audio": 2}


def _tag_runs(a, b, row_base, tags):
    # the presentation text span mixes tags (vision pads carry the video modality): one mod segment per tag run
    tags = tags.view(-1).tolist()
    runs = []
    run_start = 0
    for i in range(1, b - a + 1):
        if i == b - a or tags[i] != tags[run_start]:
            runs.append((a + run_start, a + i, row_base + int(tags[run_start])))
            run_start = i
    return runs


def _text_segments(n, tags, row_base):
    return _tag_runs(0, n, row_base, tags) if tags is not None else [(0, n, row_base + SEG_TAG["text"])]


def _text_positions(n, origin):
    positions = torch.zeros(n, 3, dtype=torch.float64)
    positions[:, 0] = origin + torch.arange(n, dtype=torch.float64)
    return positions


def _mod_row(vecs, row, dtype):
    # row is a mod-row index, or a per-token LongTensor of mod-row indices
    return vecs[row].to(dtype)


def _mod_scale_shift(h, shift, scale, segments):
    # segments: [(start, stop, mod_row)] covering h contiguously.
    for a, b, row in segments:
        h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
    return h


def _mod_gate(x, gate, other, segments):
    # other is the fresh attn/mlp output: accumulate the gated residual into the stream in place, one fused kernel per segment
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], _mod_row(gate, row, x.dtype))
    return x


class RefinerBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, eps, qk_eps, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)

    def forward(self, x, transformer_options={}):
        # attn/mlp outputs are fresh: accumulate residuals in place
        x = self.attn(self.norm1(x), transformer_options=transformer_options).add_(x)
        return self.mlp(self.norm2(x)).add_(x)


class TokenRefiner(nn.Module):
    def __init__(self, num_layers, hidden, heads, head_dim, ffn, eps, qk_eps, final_eps,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            RefinerBlock(hidden, heads, head_dim, ffn, eps, qk_eps, dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)])
        self.final_norm = operations.RMSNorm(hidden, eps=final_eps, dtype=dtype, device=device)

    def forward(self, x, transformer_options={}):
        for block in self.blocks:
            x = block(x, transformer_options=transformer_options)
        return self.final_norm(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden, heads, head_dim, ffn, t_dim, eps, qk_eps,
                 apply_silu=True, adaln_dtype=None, gate_compress=False, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.norm2 = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.attn = Attention(hidden, heads, head_dim, qk_eps, gate_compress=gate_compress,
                              dtype=dtype, device=device, operations=operations)
        self.mlp = MLP(hidden, ffn, dtype=dtype, device=device, operations=operations)
        self.adaln_proj = AdalnProj(t_dim, hidden, 6, 3, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)

    def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
        attention = self.attn if attention is None else attention
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
        h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
        x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
        h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
        if h.shape[0] <= MLP_CHUNK_TOKENS:
            return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
        # halves the [tokens, 2 * ffn] fc1 buffer
        for hs in h.tensor_split(2):
            hs.copy_(self.mlp(hs))
        return _mod_gate(x, gate_mlp, h, mod_segments)


class FinalLayer(nn.Module):
    def __init__(self, hidden, t_dim, video_dim, audio_dim, eps, apply_silu=True, adaln_dtype=None, pdd_steps=1,
                 dtype=None, device=None, operations=None):
        super().__init__()
        self.video_dim = video_dim
        self.norm = operations.RMSNorm(hidden, eps=eps, dtype=dtype, device=device)
        self.adaln_proj = AdalnProj(t_dim, hidden, 2, 1, apply_silu=apply_silu,
                                    dtype=adaln_dtype if adaln_dtype is not None else dtype,
                                    device=device, operations=operations)
        # output heads are the checkpoint's fp32 island; norm/adaln are stored at model dtype.
        # a PDD checkpoint ships pdd_steps stacked heads per stream (a PDD LoRA grows plain heads to the same layout)
        self.video_out = operations.Linear(hidden, video_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)
        self.audio_out = None
        if audio_dim is not None:
            self.audio_out = operations.Linear(hidden, audio_dim * pdd_steps, bias=True, dtype=torch.float32, device=device)

    @property
    def pdd_steps(self):
        return self.video_out.weight.shape[0] // self.video_dim

    def _modulate(self, x, shift, scale, seg):
        # seg: (start, stop, row) of a target stream, where row is a mod-row index or a per-token blend (see _mod_row)
        a, b, row = seg
        return (self.norm(x[a:b]) * (1.0 + _mod_row(scale, row, scale.dtype)) + _mod_row(shift, row, shift.dtype)).to(torch.float32)

    def forward(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, grids):
        # grids: one decreasing sigma grid (pdd_steps + 1 points) per output stream, video first; a
        # model without an audio stream passes one grid
        shift, scale = self.adaln_proj(t_emb)
        n = self.pdd_steps
        if n > 1:
            # a step consumes the heads of the grid intervals it spans
            if sample_sigmas is None:
                raise ValueError("MiniMax H3 PDD heads need the sampler's sigma schedule")
            i = int((sample_sigmas - sigma).abs().argmin())
            sigma_next = sample_sigmas[min(i + 1, sample_sigmas.shape[0] - 1)]
            start, stop = (min(range(n + 1), key=lambda k: abs(grids[0][k] - float(s))) for s in (sigma, sigma_next))
            start = min(start, n - 1)
            stop = max(stop, start + 1)
        out = []
        for head, seg, grid in zip((self.video_out, self.audio_out), (video_seg, audio_seg), grids):
            h = self._modulate(x, shift, scale, seg)
            out.append(head(h) if n == 1 else _pdd_head(head, h, grid, start, stop))
        return out


def _pdd_head(head, h, grid, start, stop):
    # PDD head bank: row block 0 is a full head, later blocks are offsets from it;
    # the step from grid[start] to grid[stop] takes the dt-weighted mean of the heads it spans
    dt = [grid[k] - grid[k + 1] for k in range(start, stop)]
    w = torch.tensor(dt, dtype=h.dtype, device=h.device) / sum(dt)
    with comfy.ops.CastBiasWeightContext(head, h, offloadable=True) as (weight, bias):
        rows = weight.reshape(len(grid) - 1, -1, weight.shape[1])
        brows = bias.reshape(len(grid) - 1, -1)
        first = max(start, 1)
        return nn.functional.linear(h, rows[0] + torch.einsum("n,noi->oi", w[first - start:], rows[first:stop]),
                                    brows[0] + torch.einsum("n,no->o", w[first - start:], brows[first:stop]))


class PackedLayout:
    """Static packed-sequence structure for one shape/conditioning signature."""

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = frame.shape[0]

        segments = [("text", text_len)]  # (kind, n_rows)
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]  # per segment: [n, 3] float64 (t, h, w)

        img_pos, img_update = [], []
        audio_pos, audio_update = [torch.zeros(0, dtype=torch.long)], [torch.zeros(0, dtype=torch.bool)]
        row = text_len

        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))
        # refs pack between text and the targets, so the target timeline starts after their spans
        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)

        if keyframes:
            # fl2va: keyframe cond rows right after text, sharing the target spatial grid;
            # anchors count from the target timeline origin, FRAME_RESCALE per pixel frame, 1.0 per audio latent frame
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(_video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    g = torch.empty(n, 3, dtype=torch.float64)
                    g[:, 0] = cursor
                    g[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(g)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    # the block's audio rows pack immediately before its video
                    # rows, both sharing the cursor origin
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        # target audio (none for the image model) then target video, always last
        if audio_t:
            segments.append(("audio", audio_t * 2))
            pos.append(_audio_grid(cursor, audio_t, *target_audio_w))
            audio_pos.append(torch.arange(row, row + audio_t * 2))
            audio_update.append(torch.ones(audio_t * 2, dtype=torch.bool))
            row += audio_t * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)  # [S, 3] float64
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        # contiguous segment table (start, stop, kind)
        # kinds: text / cond / cond_audio / ref_img / ref_audio / audio / video
        # the packed sequence is uniform per segment in (modality tag, timestep class),
        # except the text span (tag runs resolved at forward time from the presentation tags)
        seg_abs = []
        off = 0
        for kind, n in segments:
            seg_abs.append((off, off + n, kind))
            off += n
        self.segments = seg_abs


# Block-causal chunk streaming (SenseNova-Realita, sensenova_realita/streaming.py and models/kv_cache.py, Apache-2.0):
# each 5-latent chunk attends to cached K/V of the global prompt, the references, the active motion prompt and a short
# clean history, then a clean pass commits it. K is cached before RoPE, which every call re-applies at rolling positions.
STREAM_CHUNK_LATENTS = 5
STREAM_LATEST_CHUNKS = 2           # full history: the previous chunk
STREAM_AUDIO_LATEST_CHUNKS = 7     # audio-only history: the chunks before it
STREAM_ROPE_MAX_CHUNK_OFFSET = 7
STREAM_PROMPT_ORIGIN = 20480
STREAM_MEDIA_ORIGIN = 30000


def _ceil_boundary(value):
    nearest = round(value)
    return nearest if math.isclose(value, nearest, rel_tol=0.0, abs_tol=1e-9) else math.ceil(value)


def stream_chunks(latent_t, audio_t):
    """(frame_start, frame_end, audio_start, audio_end) per streaming chunk; audio splits at the chunk's time boundary."""
    times = _video_t_starts(latent_t)
    chunks = []
    f0 = a0 = 0
    while f0 < latent_t:
        f1 = min(f0 + STREAM_CHUNK_LATENTS, latent_t)
        a1 = audio_t if f1 == latent_t else min(_ceil_boundary(times[f1]), audio_t)
        chunks.append((f0, f1, a0, a1))
        f0, a0 = f1, a1
    return chunks


class StreamPlan:
    """Chunk positions and history policy of one sampler call; segment_starts are where each motion prompt starts."""

    def __init__(self, latent_t, lat_h, lat_w, audio_t, segment_starts):
        self.frame_size = (lat_h, lat_w)
        self.frame, self.w_grid = _frame_grid(lat_h, lat_w)
        self.chunks = stream_chunks(latent_t, audio_t)
        self.times = [STREAM_MEDIA_ORIGIN + t for t in _video_t_starts(latent_t)]
        self.segment_starts = segment_starts

    def segment(self, c):
        return bisect.bisect_right(self.segment_starts, c) - 1

    def sink(self, segment):
        # every segment anchors on one clean chunk: chunk 0, then the chunk before the prompt switch
        return max(self.segment_starts[segment] - 1, 0)

    def _time(self, c):
        return self.times[self.chunks[c][0]]

    def positions(self, c, current, kinds=("video", "audio")):
        """Rows of chunk c (video then channel-major audio) as seen from chunk current."""
        f0, f1, a0, a1 = self.chunks[c]
        parts = []
        if "video" in kinds:
            video = torch.empty(f1 - f0, self.frame.shape[0], 3, dtype=torch.float64)
            video[:, :, 0] = torch.tensor(self.times[f0:f1], dtype=torch.float64)[:, None]
            video[:, :, 1:] = self.frame[None]
            parts.append(video.reshape(-1, 3))
        if "audio" in kinds:
            parts.append(_audio_grid(STREAM_MEDIA_ORIGIN + a0, a1 - a0, float(self.w_grid[0]), float(self.w_grid[-1])))
        pos = torch.cat(parts)
        # the segment's sink takes chunk 0's time; past the trained offset the current chunk stays in the last slot and the history slides with it
        origin = self.sink(self.segment(current))
        shift = self._time(0) - self._time(origin)
        if c != origin and current - origin > STREAM_ROPE_MAX_CHUNK_OFFSET:
            shift = self._time(origin + STREAM_ROPE_MAX_CHUNK_OFFSET) + shift - self._time(current)
        pos[:, 0] += shift
        return pos

    def full_history(self, c):
        sink = self.sink(self.segment(c))
        return ({sink} if sink < c else set()) | set(range(max(0, c - STREAM_LATEST_CHUNKS + 1), c))

    def audio_history(self, c):
        return set(range(max(0, c - STREAM_AUDIO_LATEST_CHUNKS + 1), c))

    def history(self, c):
        """Committed entries chunk c attends to; a prompt switch starts over from the sink."""
        segment = self.segment(c)
        if c == self.segment_starts[segment]:
            sink = self.sink(segment)
            keys = [("video", sink), ("audio", sink)] if sink < c else []
        else:
            full = self.full_history(c)
            keys = []
            for i in sorted(full | self.audio_history(c)):
                if i in full:
                    keys.append(("video", i))
                keys.append(("audio", i))
        # chunks past the end of a shorter audio stream commit no audio entry
        return [(kind, i) for kind, i in keys if kind == "video" or self.chunks[i][3] > self.chunks[i][2]]

    def keeps(self, c, key):
        # after chunk c commits keep what chunk c + 1 attends to; older chunks keep their audio rows only
        kind, i = key
        return i in self.full_history(c + 1) or (kind == "audio" and i in self.audio_history(c + 1))

    def chunk_slots(self):
        """{kind: (slots, rows)} of the committed chunks a history keeps at once."""
        committed = self.chunks[:-1]  # the last chunk is never committed
        if not committed:
            return {}
        audio = [2 * (a1 - a0) for _, _, a0, a1 in committed if a1 > a0]
        slots = {"video": (min(STREAM_LATEST_CHUNKS, len(committed)), max((f1 - f0) * self.frame.shape[0] for f0, f1, _, _ in committed))}
        if audio:
            slots["audio"] = (min(STREAM_AUDIO_LATEST_CHUNKS, len(audio)), max(audio))
        return slots


def _quantize_kv(t):
    qdata, params = quantize_cache(t, "int8")
    return comfy.quant_ops.QuantizedTensor(qdata, "TensorWiseINT8Layout", params)


@functools.lru_cache(maxsize=16)
def _kv_template(rows, heads, head_dim, dtype):
    # meta (K, V) layout of one entry, cached: quantizing on meta takes ~2 ms
    return [_quantize_kv(torch.empty((rows * heads, head_dim), device="meta", dtype=dtype)) for _ in range(2)]


def _cat_kv(entries):
    # the entries' rows as one quantized tensor, for a single dequantize
    inner, ctx = [t.__tensor_flatten__() for t in entries][0]
    ctx["non_tensor_fields"]["orig_shape"] = (sum(t.shape[0] for t in entries), *entries[0].shape[1:])
    return comfy.quant_ops.QuantizedTensor.__tensor_unflatten__({attr: torch.cat([getattr(t, attr) for t in entries]) for attr in inner}, ctx, 0, 0)


def _kv_slot(rows, num_blocks, heads, head_dim, dtype):
    size = comfy.memory_management.vram_aligned_size(_kv_template(rows, heads, head_dim, dtype))
    return nn.ModuleList([comfy.ops.WritableWeight((size,), torch.uint8) for _ in range(num_blocks)])


@contextlib.contextmanager
def _writable_values(owner, layers, device, written):
    """Device values of writable weights; the written ones write back on exit."""
    with contextlib.ExitStack() as stack:
        unprefetched = [layer for layer in layers if layer.comfy_cast_weights and not hasattr(layer, "_prefetch")]
        if unprefetched:
            stack.callback(comfy.model_prefetch.cleanup_prefetched_modules, owner, unprefetched)
            comfy.model_prefetch.pin_modules(unprefetched, device)
        yield [stack.enter_context(layer.access(device, write=layer in written))[0] for layer in layers]


class StreamHistory(nn.Module):
    """Writable stream state carried between calls: K/V slots per CFG branch and the decode context."""
    comfy_writable = True

    def __init__(self, branches, slots, num_blocks, heads, head_dim, dtype, context_shapes):
        super().__init__()
        self.branches = nn.ModuleList([nn.ModuleDict({kind: nn.ModuleList([_kv_slot(rows, num_blocks, heads, head_dim, dtype) for _ in range(count)])
                                                      for kind, (count, rows) in slots.items()}) for _ in range(branches)])
        self.context = nn.ModuleList([comfy.ops.WritableWeight(shape, torch.float32) for shape in context_shapes])

    def get_dynamic_vram__units(self):
        return [layer for branch in self.branches for slots in branch.values() for slot in slots for layer in slot] + list(self.context), []

    @contextlib.contextmanager
    def decode_context(self, device):
        """(video latents, audio latents, decoder overlap frames), written back after use."""
        with _writable_values(self, list(self.context), device, list(self.context)) as values:
            yield values


class StreamCache:
    """Per-block int8 (K, V) entries of one CFG branch in writable slots; the video and audio slots carry over between calls."""

    def __init__(self, plan, heads, head_dim, dtype, history, call, entries, prompt_keys):
        self.plan = plan
        # no `dtype` attribute: _apply_model casts every extra cond that has one
        self.heads, self.head_dim, self.kv_dtype = heads, head_dim, dtype
        self.pools = {kind: list(slots) for kind, slots in [*history.items(), *call.items()]}
        self.call_slots = [slot for slots in call.values() for slot in slots]
        # entries: earlier calls' (kind, chunk, slot index, rows)
        self.entries = {(kind, c): (self.pools[kind][index], rows) for kind, c, index, rows in entries}
        taken = [slot for slot, _ in self.entries.values()]
        self.free = {kind: [slot for slot in slots if slot not in taken] for kind, slots in self.pools.items()}
        self.prompt_keys = prompt_keys
        self.fixed_positions = {}
        self.prompt = None

    def record(self, last):
        """What the next call continues from after chunk `last`."""
        segment = self.plan.segment(last)
        entries = [[kind, c, self.pools[kind].index(slot), rows] for (kind, c), (slot, rows) in self.entries.items() if kind in ("video", "audio")]
        return {"entries": entries, "segment": self.plan.segment_starts[segment], "prompt": self.prompt_keys[segment]}

    def claim(self, key, rows):
        kind, c = key
        if kind in ("video", "audio"):
            # committing chunk c drops what chunk c + 1 won't attend to; it writes into those slots, each block reading its prefix first
            for old in [k for k in self.entries if k[0] in ("video", "audio") and not self.plan.keeps(c, k)]:
                self.release(old)
        self.entries[key] = (self.free[kind].pop(), rows)
        return self.entries[key]

    def release(self, key):
        slot, _ = self.entries.pop(key)
        self.free[key[0]].append(slot)

    @contextlib.contextmanager
    def layer(self, i, device, read, write):
        """Block i's (K, V) views of the read entries and of the entries being written; a written entry can share a read entry's slot."""
        layers = list(dict.fromkeys(slot[i] for slot, _ in read + write))
        with _writable_values(self, layers, device, [slot[i] for slot, _ in write]) as values:
            values = dict(zip(layers, values))
            views = [comfy.memory_management.interpret_gathered_like(_kv_template(rows, self.heads, self.head_dim, self.kv_dtype), values[slot[i]])
                     for slot, rows in read + write]
            yield views[:len(read)], views[len(read):]

    def positions(self, key, current):
        kind, i = key
        if kind in ("video", "audio"):
            return self.plan.positions(i, current, (kind,))
        return self.fixed_positions[key]


def _rows_mod_index(rows_t, tag, t_row):
    # per-row timestep values -> per-row mod-row indices into the t_emb table
    levels = rows_t.unique()
    base = torch.tensor([t_row[v] * 3 + tag for v in levels.tolist()], dtype=torch.long, device=rows_t.device)
    return base[torch.searchsorted(levels, rows_t)]


def _masked_rows_t(m, sigma, t, t_pin):
    # mask value m puts a row at sigma = m * sigma_stream, fully kept rows pin at the cond timestep; (uniform t, per-row t)
    if m is None:
        return t, None
    rows_t = (1.0 - m * sigma).clamp(max=t_pin)
    if rows_t.unique().numel() == 1:
        return float(rows_t[0]), None
    return t, rows_t


class MiniMaxH3Model(nn.Module):
    def __init__(self, hidden_size=5376, num_layers=50, token_refiner_num_layers=2,
                 num_attention_heads=56, attention_head_dim=128, ffn_hidden_size=14336,
                 latents_dim=24, audio_latents_dim=32, patch_size=(1, 2, 2), text_dim=5120,
                 timestep_input_dim=256, time_embed_hidden_size=5376, time_embed_dim=2688,
                 rope_inv_freq_len=16, norm_eps=1e-5, qk_norm_eps=1e-5, final_norm_eps=1e-5,
                 sigma_shift_video=12.0, sigma_shift_audio=3.0,
                 adaln_curve_grid=None, gate_compress=False, pdd_steps=1,
                 image_model=None, dtype=None, device=None, operations=None, **kwargs):
        super().__init__()
        self.dtype = dtype
        self.hidden_size = hidden_size
        self.patch_size = tuple(patch_size)
        self.latents_dim = latents_dim
        self.audio_latents_dim = audio_latents_dim
        self.sigma_shift_video = sigma_shift_video
        self.sigma_shift_audio = sigma_shift_audio
        self.use_adaln_curves = adaln_curve_grid is not None
        # curve-form checkpoints replace the time embedder and full-width adaln weights with a small shared basis of the time-embedding curve
        curve = {"apply_silu": not self.use_adaln_curves,
                 "adaln_dtype": torch.float32 if self.use_adaln_curves else dtype}
        video_patch_dim = latents_dim * self.patch_size[0] * self.patch_size[1] * self.patch_size[2]

        self.video_patch_proj = operations.Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        if audio_latents_dim is not None:
            self.audio_patch_proj = operations.Linear(audio_latents_dim, hidden_size, bias=True, dtype=torch.float32, device=device)
        self.condition_proj = operations.Linear(text_dim, hidden_size, bias=True, dtype=dtype, device=device)
        if self.use_adaln_curves:
            self.register_buffer("adaln_t_table", torch.empty(adaln_curve_grid, time_embed_dim, dtype=torch.float32))
        else:
            self.time_embedder = TimeEmbedder(timestep_input_dim, time_embed_hidden_size, time_embed_dim,
                                              dtype=torch.float32, device=device, operations=operations)
        self.rope = nn.Module()
        self.rope.register_buffer("inv_freq", torch.empty(rope_inv_freq_len, dtype=torch.float32))
        self.token_refiner = TokenRefiner(token_refiner_num_layers, hidden_size, num_attention_heads,
                                          attention_head_dim, ffn_hidden_size, norm_eps, qk_norm_eps,
                                          final_norm_eps, dtype=dtype, device=device, operations=operations)
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_attention_heads, attention_head_dim, ffn_hidden_size,
                     time_embed_dim, norm_eps, qk_norm_eps, **curve, gate_compress=gate_compress,
                     dtype=dtype, device=device, operations=operations)
            for _ in range(num_layers)])
        self.final_layer = FinalLayer(hidden_size, time_embed_dim, video_patch_dim, audio_latents_dim,
                                      final_norm_eps, **curve, pdd_steps=pdd_steps, dtype=dtype, device=device, operations=operations)

    def preprocess_text_embeds(self, text_states):
        """[B, L, text_dim] Qwen states -> [B, L, hidden] refined text embeds."""
        if text_states.shape[-1] == self.hidden_size:
            return text_states
        return self.token_refiner(self.condition_proj(text_states[0])).unsqueeze(0)

    def rope_freqs(self, position_ids, device):
        # [S, 3] float64 -> [S, 96] fp32
        pos = position_ids.to(torch.float32).to(device)
        inv = comfy.model_management.cast_to(self.rope.inv_freq, device=device)
        per_axis = pos.unsqueeze(-1) * inv.view(1, 1, -1)      # [S, 3, 16]
        t_f, h_f, w_f = per_axis.unbind(dim=1)
        half = torch.cat((t_f, h_f, w_f), dim=-1)              # [S, 48]
        return torch.cat((half, half), dim=-1)                 # [S, 96]

    def _cond_video_rows(self, payload, device):
        """Concatenated visual condition rows (normalized latents -> patchified), with condition noise augmentation."""
        rows = []
        aug = payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP)
        seed = int(payload.get("seed", 0))
        # every condition intentionally restarts the same RNG stream
        for z in payload.get("cond_video_latents", []):
            r = patchify_video(z.to(torch.float32), self.patch_size)
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _cond_audio_rows(self, payload, device):
        rows = []
        aug = payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP)
        seed = int(payload.get("seed", 0)) + 1
        for z in payload.get("cond_audio_latents", []):
            r = pack_audio(z.to(torch.float32))
            if aug < 1.0:
                gen = torch.Generator("cpu").manual_seed(seed)
                noise = torch.randn(r.shape, generator=gen, dtype=torch.float32)
                r = aug * r + (1.0 - aug) * noise.to(r.device)
            rows.append(r.to(device))
        return torch.cat(rows, dim=0) if rows else None

    def _embed_and_pack(self, video_x, audio_x, context, layout, payload, transformer_options):
        device = video_x.device
        dtype = context.dtype
        img_update = layout.img_update.to(device)
        audio_update = layout.audio_update.to(device)
        video_rows = patchify_video(video_x.to(torch.float32), self.patch_size)
        cond_video_rows = self._cond_video_rows(payload, device)

        all_video_rows = video_rows
        if cond_video_rows is not None:
            all_video_rows = torch.empty(img_update.shape[0], video_rows.shape[1], dtype=torch.float32, device=device)
            all_video_rows[~img_update] = cond_video_rows
            all_video_rows[img_update] = video_rows
        video_embed = self.video_patch_proj(all_video_rows).to(dtype)

        if audio_x is not None:
            audio_rows = pack_audio(audio_x.to(torch.float32))
            cond_audio_rows = self._cond_audio_rows(payload, device)
            all_audio_rows = audio_rows
            if cond_audio_rows is not None:
                all_audio_rows = torch.empty(audio_update.shape[0], audio_rows.shape[1], dtype=torch.float32, device=device)
                all_audio_rows[~audio_update] = cond_audio_rows
                all_audio_rows[audio_update] = audio_rows
            audio_embed = self.audio_patch_proj(all_audio_rows).to(dtype)
        text_states = context[0]
        if text_states.shape[-1] != self.hidden_size:
            text_states = self.token_refiner(self.condition_proj(text_states),
                                             transformer_options=transformer_options)

        # segments are contiguous: assemble by slices, embed rows follow segment order
        h = torch.empty(layout.seq_len, self.hidden_size, dtype=dtype, device=device)
        voff = aoff = 0
        for a, b, kind in layout.segments:
            n = b - a
            if kind == "text":
                h[a:b] = text_states
            elif kind in ("cond", "ref_img", "video"):
                h[a:b] = video_embed[voff:voff + n]
                voff += n
            else:  # ref_audio / audio
                h[a:b] = audio_embed[aoff:aoff + n]
                aoff += n
        return h

    def _time_embedding(self, unique_t, device, dtype):
        t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
        if self.use_adaln_curves:
            # adaln projections consume interpolated coordinates of the time-embedding curve
            table = comfy.model_management.cast_to(self.adaln_t_table, device=device)
            pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)     # t in [0,1] -> fractional grid index, out-of-range t clamps to the curve ends
            i0 = pos.floor().long().clamp(max=table.shape[0] - 2)   # lower grid row, max-clamp keeps t=1.0 on the last interval instead of reading past the table
            return torch.lerp(table[i0], table[i0 + 1], (pos - i0).unsqueeze(1))  # blend the two rows by the fractional part
        return self.time_embedder(t_vals).to(dtype)

    def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
        device = h.device
        # rotation table computed once per forward, consumed by the kitchen split-half rope
        rope_freqs = rope_rotation_table(self.rope_freqs(layout.position_ids, device), h.dtype)

        patches_replace = transformer_options.get("patches_replace", {})
        blocks_replace = patches_replace.get("dit", {})
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), device, transformer_options)
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            if ("double_block", i) in blocks_replace:
                def block_wrap(args):
                    return {"img": block(args["img"], args["t_emb"], args["mod_segments"], args["rope_freqs"],
                                         transformer_options=args["transformer_options"], attention=args.get("attention"))}
                h = blocks_replace[("double_block", i)](
                    {"img": h, "t_emb": t_emb, "mod_segments": mod_segments, "rope_freqs": rope_freqs,
                     "layout": layout, "transformer_options": transformer_options},
                    {"original_block": block_wrap})["img"]
            else:
                h = block(h, t_emb, mod_segments, rope_freqs, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        return h

    def _stream_attention(self, attn, x, q_table, k_table, prefix, store, split, causal=False, rope_freqs=None, transformer_options={}):
        s = x.shape[0]
        q, k, v = attn.qkv_proj(x).split(attn.heads * attn.head_dim, dim=-1)
        q = attn.q_norm(q.view(s, attn.heads, attn.head_dim))
        k = attn.k_norm(k.view(s, attn.heads, attn.head_dim))
        v = v.view(s, attn.heads, attn.head_dim)

        def dequantize(entries):
            # row-wise, so one dequantize over all entries is exact
            return [_cat_kv(t).dequantize().view(-1, attn.heads, attn.head_dim) for t in zip(*entries)]

        prefix = [dequantize(prefix)] if prefix else []
        if store:
            # after the prefix read: the stored entries may overwrite slots of entries this commit drops
            for (dest_k, dest_v), a, b in zip(store, k.split(split), v.split(split)):
                dest_k.copy_(_quantize_kv(a))
                dest_v.copy_(_quantize_kv(b))
        runs = [(0, s, prefix)]
        if causal:
            # each run attends to the prefix, the runs stored before it and itself
            runs = [(r1 - n, r1, prefix + ([dequantize(store[:j])] if j else [])) for j, (n, r1) in enumerate(zip(split, itertools.accumulate(split)))]
        rot = q_table.shape[-3] * 2
        out = []
        for r0, r1, keys in runs:
            qr, kr, vr = q[r0:r1], k[r0:r1], v[r0:r1]
            if keys:
                kr = torch.cat([key for key, _ in keys] + [kr])
                vr = torch.cat([value for _, value in keys] + [vr])
            comfy.quant_ops.ck.apply_rope_split_half1_(qr.unsqueeze(0)[..., :rot], q_table[:, r0:r1])
            comfy.quant_ops.ck.apply_rope_split_half1_(kr.unsqueeze(0)[..., :rot], k_table[:, :k_table.shape[1] - s + r1])
            qr, kr, vr = (AttentionTensorContainer(t.transpose(0, 1).unsqueeze(0)) for t in (qr, kr, vr))
            out.append(optimized_attention(qr, kr, vr, attn.heads, preferred_attention=attn.comfy_attention, mask=None, skip_reshape=True,
                                           transformer_options=transformer_options).squeeze(0))
        return attn.out_proj(out[0] if len(out) == 1 else torch.cat(out))

    def _stream_pass(self, h, t_emb, mod_segments, positions, cache, keys, current, commit, transformer_options, causal=False):
        """Run the blocks over rows h attending to the cached entries `keys` and to themselves; commit caches the K/V of h's (key, rows) runs."""
        device = h.device
        key_positions = torch.cat([cache.positions(key, current) for key in keys] + [positions])
        k_table = rope_rotation_table(self.rope_freqs(key_positions, device), h.dtype)
        q_table = k_table[:, k_table.shape[1] - h.shape[0]:]
        read = [cache.entries[key] for key in keys]
        write = [cache.claim(key, n) for key, n in commit]
        # a slot that is read and then rewritten keeps its contents
        for entries, read_before_write in ((write, False), (read, True)):
            for slot, _ in entries:
                for layer in slot:
                    layer.read_before_write = read_before_write
        split = [n for _, n in commit]
        units = [(block, *dict.fromkeys(slot[i] for slot, _ in read + write)) for i, block in enumerate(self.blocks)]
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(units, device, transformer_options)
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block, malloc_scope="block")
            transformer_options["block_index"] = i
            with cache.layer(i, device, read, write) as (prefix, store):
                attention = functools.partial(self._stream_attention, block.attn, q_table=q_table, k_table=k_table, prefix=prefix, store=store, split=split,
                                              causal=causal)
                h = block(h, t_emb, mod_segments, None, transformer_options=transformer_options, attention=attention)
            # drop the slot views before leaving the block's allocation scope
            del attention, prefix, store
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, None, malloc_scope="block")
        return h

    def _stream_text(self, text, tags, positions, cache, keys, store_key, transformer_options):
        # prompts are cached clean, t = 1, with the presentation's modality tags
        t_emb = self._time_embedding([1.0], text.device, text.dtype)
        self._stream_pass(text.clone(), t_emb, _text_segments(text.shape[0], tags, 0), positions, cache, keys, 0, [(store_key, text.shape[0])], transformer_options)
        cache.fixed_positions[store_key] = positions

    def _stream_conditions(self, video_x, audio_x, context, payload, cache, vis_aug, aud_aug, segment, transformer_options):
        """Cache the prompt, references and motion prompt of `segment` in one causal pass."""
        n = context.shape[1]
        refs = payload.get("refs")
        unique_t = sorted({1.0, vis_aug, aud_aug} if refs else {1.0})
        t_row = {t: i for i, t in enumerate(unique_t)}
        runs = [(("global", 0), context[0], _text_segments(n, payload.get("text_token_tags"), t_row[1.0] * 3), _text_positions(n, 0))]
        if refs:
            # the reference rows follow the prompt as in ref2va: visual refs at the cond timestep, audio refs clean
            layout = PackedLayout(n, 0, video_x.shape[3], video_x.shape[4], 0, refs=refs)
            h = self._embed_and_pack(video_x[:, :, :0], audio_x[..., :0], context, layout, payload, transformer_options)[n:]
            seg_t = {"ref_img": vis_aug, "ref_audio": aud_aug}
            runs.append((("reference", 0), h, [(a - n, b - n, t_row[seg_t[kind]] * 3 + SEG_TAG[kind]) for a, b, kind in layout.segments if kind in seg_t],
                         layout.position_ids[n:]))
        motion = payload.get("motion_prompts", [])
        if motion:
            embeds, tags, _, _ = motion[segment]
            runs.append((("prompt", segment), embeds, _text_segments(embeds.shape[0], tags, t_row[1.0] * 3), _text_positions(embeds.shape[0], STREAM_PROMPT_ORIGIN)))
            cache.prompt = segment
        offsets = [0, *itertools.accumulate(rows.shape[0] for _, rows, _, _ in runs)]
        mod_segments = [(a + o, b + o, row) for o, (_, _, segments, _) in zip(offsets, runs) for a, b, row in segments]
        self._stream_pass(torch.cat([rows for _, rows, _, _ in runs]), self._time_embedding(unique_t, video_x.device, context.dtype), mod_segments,
                          torch.cat([positions for *_, positions in runs]), cache, [], 0, [(key, rows.shape[0]) for key, rows, _, _ in runs],
                          transformer_options, causal=True)
        for key, _, _, positions in runs:
            cache.fixed_positions[key] = positions

    def _stream_plan(self, latent_shapes, segment_starts):
        video_shape = latent_shapes[0]
        _, ph, pw = self.patch_size
        return StreamPlan(video_shape[2], -(-video_shape[3] // ph) * ph, -(-video_shape[4] // pw) * pw, latent_shapes[1][-1], segment_starts)

    def stream_history(self, latent_shapes, branches, dtype):
        """The empty StreamHistory of a stream sampled with `branches` CFG branches."""
        plan = self._stream_plan(latent_shapes, [0])
        video_shape, audio_shape = latent_shapes[0], latent_shapes[1]
        # last: the video decoder's overlap, 5 frames at 16 px per latent
        context = [(1, video_shape[1], 2 * STREAM_CHUNK_LATENTS, *video_shape[3:]),
                   (1, *audio_shape[1:-1], 2 * max(a1 - a0 for _, _, a0, a1 in plan.chunks)),
                   (1, 3, 5, video_shape[3] * 16, video_shape[4] * 16)]
        attn = self.blocks[0].attn
        return StreamHistory(branches, plan.chunk_slots(), len(self.blocks), attn.heads, attn.head_dim, dtype, context)

    def stream_cache(self, latent_shapes, text_len, payload, dtype, history, record, first):
        """One CFG branch's StreamCache from chunk `first` on, continuing `record` in its `history` slots."""
        if payload.get("keyframes"):
            raise ValueError("MiniMax H3 Stream Sampler doesn't support guide frames: remove first_frame/last_frame and MiniMax H3 Add Guide.")
        motion = payload.get("motion_prompts", [])
        keys = [key for _, _, _, key in motion] or [None]
        # the same first prompt continues its segment; a new one starts at the call's first chunk
        start = record.get("segment", 0) if keys[0] == record.get("prompt") else first
        plan = self._stream_plan(latent_shapes, [start] + [first + s for _, _, s, _ in motion[1:]])
        call = {"global": text_len}
        if payload.get("refs"):
            lat_h, lat_w = plan.frame_size
            call["reference"] = PackedLayout(text_len, 0, lat_h, lat_w, 0, refs=payload["refs"]).position_ids.shape[0] - text_len
        if motion:
            call["prompt"] = max(embeds.shape[0] for embeds, _, _, _ in motion)
        attn = self.blocks[0].attn
        call = {kind: [_kv_slot(rows, len(self.blocks), attn.heads, attn.head_dim, dtype)] for kind, rows in call.items()}
        return StreamCache(plan, attn.heads, attn.head_dim, dtype, history, call, record.get("entries", []), keys)

    def _forward_stream(self, video_x, audio_x, context, payload, stream, cache, sigma_v, t_v, t_a, shift_v, shift_a, vis_aug, aud_aug,
                        transformer_options, denoise_mask=None, audio_denoise_mask=None):
        """One call of the streaming sampler: denoise or commit chunk stream.chunk; the rest of the latent gets zero velocity."""
        device, dtype = video_x.device, context.dtype
        lat_h, lat_w = video_x.shape[3], video_x.shape[4]
        motion = payload.get("motion_prompts", [])
        plan = cache.plan
        c = stream.chunk
        segment = plan.segment(c)
        if ("global", 0) not in cache.entries:
            self._stream_conditions(video_x, audio_x, context, payload, cache, vis_aug, aud_aug, segment, transformer_options)
        keys = [key for key in (("global", 0), ("reference", 0)) if key in cache.entries]
        if motion and not stream.commit:
            if cache.prompt != segment:
                if cache.prompt is not None:
                    cache.release(("prompt", cache.prompt))
                embeds, tags, _, _ = motion[segment]
                self._stream_text(embeds, tags, _text_positions(embeds.shape[0], STREAM_PROMPT_ORIGIN), cache, keys, ("prompt", segment), transformer_options)
                cache.prompt = segment
            keys = keys + [("prompt", segment)]
        keys = keys + plan.history(c)

        f0, f1, a0, a1 = plan.chunks[c]
        video_rows = patchify_video(video_x[:, :, f0:f1].to(torch.float32), self.patch_size)
        audio_rows = pack_audio(audio_x[..., a0:a1].to(torch.float32))
        h = torch.cat([self.video_patch_proj(video_rows).to(dtype), self.audio_patch_proj(audio_rows).to(dtype)])
        nv, ns = video_rows.shape[0], h.shape[0]
        if stream.commit:
            # the committing pass sees the finished chunk as clean
            video_t, video_rows_t, audio_t, audio_rows_t = 1.0, None, 1.0, None
        else:
            m = None
            if denoise_mask is not None:
                m = mask_row_values(denoise_mask[0, 0, f0:f1].to(torch.float32), f1 - f0, lat_h, lat_w)
            video_t, video_rows_t = _masked_rows_t(m, float(sigma_v), t_v, max(t_v, VISUAL_COND_TIMESTEP))
            m = None
            if audio_denoise_mask is not None:
                m = audio_denoise_mask[0, 0, :, a0:a1].to(torch.float32).reshape(-1)
                m = None if bool((m >= 1.0 - 1e-3).all()) else m
            audio_t, audio_rows_t = _masked_rows_t(m, 1.0 - t_a, t_a, max(t_a, AUDIO_COND_TIMESTEP))
        unique_t = {video_t, audio_t}
        for rows_t in (video_rows_t, audio_rows_t):
            if rows_t is not None:
                unique_t |= set(rows_t.unique().tolist())
        unique_t = sorted(unique_t)
        t_row = {t: i for i, t in enumerate(unique_t)}
        video_mod = t_row[video_t] * 3 if video_rows_t is None else _rows_mod_index(video_rows_t, 0, t_row)
        audio_mod = t_row[audio_t] * 3 + 2 if audio_rows_t is None else _rows_mod_index(audio_rows_t, 2, t_row)
        t_emb = self._time_embedding(unique_t, device, dtype)
        commit = []
        if stream.commit:
            commit = [(("video", c), nv), (("audio", c), ns - nv)] if ns > nv else [(("video", c), nv)]
        h = self._stream_pass(h, t_emb, [(0, nv, video_mod), (nv, ns, audio_mod)], plan.positions(c, c), cache, keys, c, commit, transformer_options)

        video_out = torch.zeros(video_x.shape, dtype=torch.float32, device=device)
        audio_out = torch.zeros(audio_x.shape, dtype=torch.float32, device=device)
        if stream.commit:
            return video_out, audio_out
        grids = (pdd_grid(self.final_layer.pdd_steps, shift_v), pdd_grid(self.final_layer.pdd_steps, shift_a))
        v, a = self.final_layer(h, t_emb, (0, nv, video_mod // 3), (nv, ns, audio_mod // 3), sigma_v,
                                transformer_options.get("sample_sigmas"), grids)
        video_out[:, :, f0:f1] = unpatchify_video(v, f1 - f0, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        audio_out[..., a0:a1] = unpack_audio(a)
        return video_out, audio_out

    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None, **kwargs):
        # the sampler carries the audio as (sigma_v / sigma_a) * x_audio; undo it outside
        # the wrappers so they and the network see the stream's own latent and velocity
        scale = float((minimax_payload or {}).get("audio_scale", 1.0))
        audio_src = x[1]
        if scale != 1.0:
            shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
            shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
            sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
            sigma_a = time_shift_sigma(sigma_v, shift_v, shift_a)
            carry = (sigma_a / sigma_v).to(audio_src.dtype)
            x = [x[0], audio_src * carry]

        compile_allocations = comfy.model_prefetch.malloc_graph_enabled(x[0].device)
        if compile_allocations:
            out = [torch.empty_like(x[0]), torch.empty_like(x[1])]
            comfy.model_prefetch.malloc_graph_begin(x[0].device)
        graph_out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, minimax_payload=minimax_payload,
                  denoise_mask=denoise_mask, audio_denoise_mask=audio_denoise_mask, **kwargs)
        if compile_allocations:
            out[0].copy_(graph_out[0])
            out[1].copy_(graph_out[1])
            del graph_out
            comfy.model_prefetch.malloc_graph_end()
        else:
            out = graph_out

        # Masked rows predict at mask * sigma; scale their velocity to match the outer x0 conversion.
        if denoise_mask is not None:
            out[0] = out[0] * denoise_mask
        if audio_denoise_mask is not None:
            out[1] = out[1] * audio_denoise_mask

        if scale != 1.0:
            # d/d(sigma_v) of the carried variable
            out[1] = ((1.0 - scale) * (audio_src * carry)
                      + (1.0 + (scale - 1.0) * sigma_a).to(out[1].dtype) * out[1])
        return out

    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, denoise_mask=None, audio_denoise_mask=None,
                 minimax_stream_cache=None, **kwargs):
        video_x, audio_x = x[0], x[1]
        orig_t, orig_h, orig_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        video_x = comfy.ldm.common_dit.pad_to_patch_size(video_x, self.patch_size)
        if video_x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = video_x.device
        dtype = context.dtype  # compute dtype

        latent_t, lat_h, lat_w = video_x.shape[2], video_x.shape[3], video_x.shape[4]
        audio_t = audio_x.shape[-1]
        text_len = context.shape[1]
        # extra_conds prebuilds the layout once per sampling run
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, audio_t):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, audio_t,
                                  keyframes=payload.get("keyframes"),
                                  refs=payload.get("refs"))

        transformer_options["minimax_h3_layout"] = layout   # segment spans for attention patches

        # model_base passes model_sampling.timestep(sigma) = sigma * 1000
        shift_v = float(transformer_options.get("minimax_h3_sigma_shift_video", self.sigma_shift_video))
        shift_a = float(transformer_options.get("minimax_h3_sigma_shift_audio", self.sigma_shift_audio))
        sigma_v = (timestep.flatten()[0] / 1000.0).float().clamp(min=1e-6)
        t_v = float(1.0 - sigma_v)
        t_a = float(1.0 - time_shift_sigma(sigma_v, shift_v, shift_a))

        # distinct timesteps are known analytically: text/pad follow video, cond rows pin near 1
        vis_aug = float(payload.get("visual_cond_noise_aug", VISUAL_COND_TIMESTEP))
        aud_aug = float(payload.get("audio_cond_noise_aug", AUDIO_COND_TIMESTEP))

        stream = transformer_options.get("minimax_h3_stream")
        if stream is not None:
            video_out, audio_out = self._forward_stream(video_x, audio_x, context, payload, stream, minimax_stream_cache, sigma_v, t_v, t_a, shift_v, shift_a,
                                                        vis_aug, aud_aug, transformer_options, denoise_mask, audio_denoise_mask)
            return [-video_out[:, :, :orig_t, :orig_h, :orig_w].to(video_x.dtype), -audio_out.to(audio_x.dtype)]

        seg_t = {"text": t_v, "video": t_v, "audio": t_a,
                 "cond": max(t_v, vis_aug), "ref_img": max(t_v, vis_aug),
                 "cond_audio": max(t_a, aud_aug), "ref_audio": max(t_a, aud_aug)}

        m = None
        if denoise_mask is not None:
            m = mask_row_values(denoise_mask[0, 0].to(torch.float32), latent_t, lat_h, lat_w)
        seg_t["video"], video_rows_t = _masked_rows_t(m, float(sigma_v), t_v, max(t_v, VISUAL_COND_TIMESTEP))
        m = None
        if audio_denoise_mask is not None:
            m = audio_denoise_mask[0, 0].to(torch.float32).reshape(-1)
            m = None if bool((m >= 1.0 - 1e-3).all()) else m
        seg_t["audio"], audio_rows_t = _masked_rows_t(m, 1.0 - t_a, t_a, max(t_a, AUDIO_COND_TIMESTEP))

        unique_t = sorted({t_v, t_a} | {seg_t[k] for _, _, k in layout.segments}
                          | (set(video_rows_t.unique().tolist()) if video_rows_t is not None else set())
                          | (set(audio_rows_t.unique().tolist()) if audio_rows_t is not None else set()))
        t_row = {t: i for i, t in enumerate(unique_t)}

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            elif kind == "video" and video_rows_t is not None:
                mod_segments.append((a, b, _rows_mod_index(video_rows_t, SEG_TAG[kind], t_row)))
            elif kind == "audio" and audio_rows_t is not None:
                mod_segments.append((a, b, _rows_mod_index(audio_rows_t, SEG_TAG[kind], t_row)))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        h = self._embed_and_pack(video_x, audio_x, context, layout, payload, transformer_options)
        t_emb = self._time_embedding(unique_t, device, dtype)
        h = self._run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        # target streams are single contiguous segments (audio then video, last two)
        va, vb, _ = next(s for s in layout.segments if s[2] == "video")
        aa, ab, _ = next(s for s in layout.segments if s[2] == "audio")
        if video_rows_t is not None:
            video_seg = (va, vb, _rows_mod_index(video_rows_t, 0, t_row) // 3)
        else:
            video_seg = (va, vb, t_row[seg_t["video"]])
        if audio_rows_t is not None:
            audio_seg = (aa, ab, _rows_mod_index(audio_rows_t, 0, t_row) // 3)
        else:
            audio_seg = (aa, ab, t_row[seg_t["audio"]])
        grids = (pdd_grid(self.final_layer.pdd_steps, shift_v), pdd_grid(self.final_layer.pdd_steps, shift_a))
        v, a = self.final_layer(h, t_emb, video_seg, audio_seg, sigma_v, transformer_options.get("sample_sigmas"), grids)

        video_out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        video_out = video_out[:, :, :orig_t, :orig_h, :orig_w]
        audio_out = unpack_audio(a)

        return [-video_out.to(video_x.dtype), -audio_out.to(audio_x.dtype)]


class MiniMaxH3ImageModel(MiniMaxH3Model):
    """MiniMax-H3-Image: the H3 DiT without the audio stream, denoising one latent frame.

    Packed sequence [text | reference images | target image]. The checkpoint's PDD head bank is distilled on
    its own sigma grid (pdd_sigmas) instead of the video models' shifted uniform grid.
    """

    def __init__(self, pdd_sigmas, pdd_steps=1, **kwargs):
        super().__init__(audio_latents_dim=None, pdd_steps=pdd_steps, **kwargs)
        self.pdd_sigmas = [float(s) for s in pdd_sigmas]

    def forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        compile_allocations = comfy.model_prefetch.malloc_graph_enabled(x.device)
        if compile_allocations:
            out = torch.empty_like(x)
            comfy.model_prefetch.malloc_graph_begin(x.device)
        graph_out = comfy.patcher_extension.WrapperExecutor.new_class_executor(
            self._forward,
            self,
            comfy.patcher_extension.get_all_wrappers(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, transformer_options)
        ).execute(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)
        if not compile_allocations:
            return graph_out
        out.copy_(graph_out)
        del graph_out
        comfy.model_prefetch.malloc_graph_end()
        return out

    def _forward(self, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        orig_h, orig_w = x.shape[3], x.shape[4]
        x = comfy.ldm.common_dit.pad_to_patch_size(x, self.patch_size)
        if x.shape[0] != 1:
            raise ValueError("MiniMax H3 supports batch size 1")
        payload = minimax_payload or {}
        device = x.device
        dtype = context.dtype

        latent_t, lat_h, lat_w = x.shape[2], x.shape[3], x.shape[4]
        text_len = context.shape[1]
        layout = payload.get("layout")
        if layout is None or layout.signature != (text_len, latent_t, lat_h, lat_w, 0):
            layout = PackedLayout(text_len, latent_t, lat_h, lat_w, 0, refs=payload.get("refs"))
        transformer_options["minimax_h3_layout"] = layout

        # model_base passes sigma * 1000; text follows the target, reference rows pin near 1
        sigma = float(timestep.flatten()[0]) / 1000.0
        t = 1.0 - sigma
        seg_t = {"text": t, "video": t, "ref_img": max(t, VISUAL_COND_TIMESTEP)}
        unique_t = sorted({seg_t[k] for _, _, k in layout.segments})
        t_row = {v: i for i, v in enumerate(unique_t)}

        text_tags = payload.get("text_token_tags")
        mod_segments = []
        for a, b, kind in layout.segments:
            row_base = t_row[seg_t[kind]] * 3
            if kind == "text" and text_tags is not None:
                mod_segments.extend(_tag_runs(a, b, row_base, text_tags))
            else:
                mod_segments.append((a, b, row_base + SEG_TAG[kind]))

        h = self._embed_and_pack(x, None, context, layout, payload, transformer_options)
        t_emb = self._time_embedding(unique_t, device, dtype)
        h = self._run_blocks(h, t_emb, mod_segments, layout, transformer_options)

        va, vb, _ = layout.segments[-1]  # the target image is the last segment
        v, = self.final_layer(h, t_emb, (va, vb, t_row[t]), None, sigma, transformer_options.get("sample_sigmas"), (self.pdd_sigmas,))
        out = unpatchify_video(v, latent_t, lat_h // 2, lat_w // 2, self.latents_dim, self.patch_size)
        return -out[:, :, :, :orig_h, :orig_w].to(x.dtype)
