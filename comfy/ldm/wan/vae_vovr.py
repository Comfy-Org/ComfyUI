# Video codecs for VOVR-Fast: TAE-bi encoder, LRCondDecoder (LRDec), and Future-Cache Wan VAE (FC-VAE).
# Reference: https://github.com/PolyU-VCLab/VOVR (MIT model card: VCLab-PolyU/VOVR)
from collections import OrderedDict
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention
import comfy.model_management
import comfy.ops
import comfy.utils
from comfy.ldm.wan.model_vovr import VOVRGrid, vovr_nlatent

ops = comfy.ops.disable_weight_init

_LR_INJECT = {0: (4, 8), 4: (4, 8), 11: (4, 4), 18: (2, 2), 22: (1, 1)}


def _conv2d(n_in: int, n_out: int, **kwargs):
    return ops.Conv2d(n_in, n_out, 3, padding=1, **kwargs)


class _Clamp(nn.Module):
    def forward(self, x):
        return torch.tanh(x / 3.0) * 3.0


class _BiMemBlock(nn.Module):
    def __init__(self, n_in: int, n_out: int, future: bool = False):
        super().__init__()
        self.future = future
        k = 3 if future else 2
        self.conv = nn.Sequential(
            _conv2d(n_in * k, n_out),
            nn.ReLU(inplace=True),
            _conv2d(n_out, n_out),
            nn.ReLU(inplace=True),
            _conv2d(n_out, n_out),
        )
        self.skip = ops.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x, past, future=None):
        inputs = (x, past, future) if self.future else (x, past)
        return self.act(self.conv(torch.cat(inputs, dim=1)) + self.skip(x))


class _SuperMemBlock(nn.Module):
    def __init__(self, n_f: int, future: bool = False):
        super().__init__()
        self.future = future
        k = 3 if future else 2
        self.conv = nn.Sequential(
            ops.Conv2d(n_f * k, n_f * k, 7, padding=3, groups=n_f * k, bias=False),
            ops.Conv2d(n_f * k, n_f * 4, 1),
            nn.ReLU(inplace=True),
            ops.Conv2d(n_f * 4, n_f, 1, bias=False),
        )

    def forward(self, x, past, future=None):
        inputs = (x, past, future) if self.future else (x, past)
        return self.conv(torch.cat(inputs, dim=1)) + x


_MEM_TYPES = (_BiMemBlock, _SuperMemBlock)


class _TPool(nn.Module):
    def __init__(self, n_f: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = ops.Conv2d(n_f * stride, n_f, 1, bias=False)

    def forward(self, x):
        _, c, h, w = x.shape
        return self.conv(x.reshape(-1, self.stride * c, h, w))


class _TGrow(nn.Module):
    def __init__(self, n_f: int, stride: int):
        super().__init__()
        self.stride = stride
        self.conv = ops.Conv2d(n_f, n_f * stride, 1, bias=False)

    def forward(self, x):
        _, c, h, w = x.shape
        return self.conv(x).reshape(-1, c, h, w)


def _lookahead_flags(spec: str | None, n_blocks: int = 9) -> list[bool]:
    per_stage = n_blocks // 3
    if spec in (None, "none", "causal"):
        return [False] * n_blocks
    if spec == "all":
        return [True] * n_blocks
    if spec.startswith("stage"):
        stages = {int(s) for s in spec[5:].split(",")}
        return [i // per_stage in stages for i in range(n_blocks)]
    if spec.startswith("first"):
        stages = {int(s) for s in spec[5:].split(",")}
        return [i // per_stage in stages and i % per_stage == 0 for i in range(n_blocks)]
    return [c == "1" for c in spec]


class _FrameState:
    def __init__(self, mod):
        self.mod = mod

    def push(self, x):
        return [self.mod(x)]

    def flush(self):
        return []


class _MemState:
    def __init__(self, mod):
        self.mod = mod
        self.past = None
        self.pending = None

    def push(self, x):
        if not self.mod.future:
            out = self.mod(x, torch.zeros_like(x) if self.past is None else self.past)
            self.past = x
            return [out]
        if self.pending is None:
            self.pending = x
            return []
        return [self._emit(x)]

    def _emit(self, right):
        p = self.pending
        out = self.mod(p, torch.zeros_like(p) if self.past is None else self.past, right)
        self.past, self.pending = p, right
        return out

    def flush(self):
        if self.mod.future and self.pending is not None:
            out = self._emit(torch.zeros_like(self.pending))
            self.pending = None
            return [out]
        return []


class _PoolState:
    def __init__(self, mod):
        self.mod = mod
        self.buf = []

    def push(self, x):
        self.buf.append(x)
        if len(self.buf) < self.mod.stride:
            return []
        out = self.mod.conv(torch.cat(self.buf, dim=1))
        self.buf = []
        return [out]

    def flush(self):
        return []


class _GrowState:
    def __init__(self, mod):
        self.mod = mod

    def push(self, x):
        return list(self.mod.conv(x).chunk(self.mod.stride, dim=1))

    def flush(self):
        return []


class _SeqStream:
    def __init__(self, seq: nn.Sequential):
        self.states = []
        for b in seq:
            if isinstance(b, _MEM_TYPES):
                self.states.append(_MemState(b))
            elif isinstance(b, _TPool):
                self.states.append(_PoolState(b))
            elif isinstance(b, _TGrow):
                self.states.append(_GrowState(b))
            else:
                self.states.append(_FrameState(b))

    def _feed(self, start: int, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        for st in self.states[start:]:
            if not frames:
                break
            frames = [y for f in frames for y in st.push(f)]
        return frames

    def push(self, x: torch.Tensor) -> list[torch.Tensor]:
        return self._feed(0, [x])

    def flush(self) -> list[torch.Tensor]:
        out = []
        for i, st in enumerate(self.states):
            out += self._feed(i + 1, st.flush())
        return out


class TAEBi(nn.Module):
    """Bidirectional-lookahead Tiny AutoEncoder for VOVR-Fast (tae_bi_ema)."""

    comfy_has_chunked_io = True
    comfy_has_chunked_encode_tiled = True

    def __init__(
        self,
        latent_channels: int = 16,
        enc_lookahead: str = "stage2",
        dec_lookahead: str = "stage2",
        super_decoder: bool = True,
        decoder_time_upscale: tuple[bool, bool, bool] = (False, True, True),
        encoder_time_downscale: tuple[bool, bool, bool] = (True, True, False),
    ):
        super().__init__()
        self.latent_channels = latent_channels
        self.super_decoder = super_decoder
        ef = iter(_lookahead_flags(enc_lookahead, 9))
        etd = encoder_time_downscale
        self.encoder = nn.Sequential(
            _conv2d(3, 64), nn.ReLU(inplace=True),
            _TPool(64, 2 if etd[0] else 1), _conv2d(64, 64, stride=2, bias=False),
            _BiMemBlock(64, 64, next(ef)), _BiMemBlock(64, 64, next(ef)), _BiMemBlock(64, 64, next(ef)),
            _TPool(64, 2 if etd[1] else 1), _conv2d(64, 64, stride=2, bias=False),
            _BiMemBlock(64, 64, next(ef)), _BiMemBlock(64, 64, next(ef)), _BiMemBlock(64, 64, next(ef)),
            _TPool(64, 2 if etd[2] else 1), _conv2d(64, 64, stride=2, bias=False),
            _BiMemBlock(64, 64, next(ef)), _BiMemBlock(64, 64, next(ef)), _BiMemBlock(64, 64, next(ef)),
            _conv2d(64, latent_channels),
        )
        df = iter(_lookahead_flags(dec_lookahead, 9))
        dtu = decoder_time_upscale
        if super_decoder:
            n_f = [512, 256, 128, 64]
            layers: list[nn.Module] = [ops.Conv2d(latent_channels, n_f[0], 1, bias=False)]
            for s in range(3):
                layers += [
                    _SuperMemBlock(n_f[s], next(df)),
                    _SuperMemBlock(n_f[s], next(df)),
                    _SuperMemBlock(n_f[s], next(df)),
                    _conv2d(n_f[s], n_f[s + 1] * 4),
                    nn.ReLU(inplace=True),
                    nn.PixelShuffle(2),
                    _TGrow(n_f[s + 1], 2 if dtu[s] else 1),
                ]
            layers += [_conv2d(n_f[3], 3)]
        else:
            n_f = [256, 128, 64, 64]
            layers = [_Clamp(), _conv2d(latent_channels, n_f[0]), nn.ReLU(inplace=True)]
            for s in range(3):
                layers += [
                    _BiMemBlock(n_f[s], n_f[s], next(df)),
                    _BiMemBlock(n_f[s], n_f[s], next(df)),
                    _BiMemBlock(n_f[s], n_f[s], next(df)),
                    nn.Upsample(scale_factor=2),
                    _TGrow(n_f[s], 2 if dtu[s] else 1),
                    _conv2d(n_f[s], n_f[s + 1], bias=False),
                ]
            layers += [nn.ReLU(inplace=True), _conv2d(n_f[3], 3)]
        self.decoder = nn.Sequential(*layers)
        self.register_buffer("latent_mean", torch.empty(latent_channels))
        self.register_buffer("latent_std", torch.empty(latent_channels))
        self.t_downscale = 2 ** sum(b.stride == 2 for b in self.encoder if isinstance(b, _TPool))
        self.t_upscale = 2 ** sum(b.stride == 2 for b in self.decoder if isinstance(b, _TGrow))
        self.frames_to_trim = self.t_upscale - 1

    def norm(self, z: torch.Tensor) -> torch.Tensor:
        mean = comfy.model_management.cast_to(self.latent_mean, dtype=z.dtype, device=z.device)[:, None, None]
        std = comfy.model_management.cast_to(self.latent_std, dtype=z.dtype, device=z.device)[:, None, None]
        return (z - mean) / std

    def denorm(self, z: torch.Tensor) -> torch.Tensor:
        mean = comfy.model_management.cast_to(self.latent_mean, dtype=z.dtype, device=z.device)[:, None, None]
        std = comfy.model_management.cast_to(self.latent_std, dtype=z.dtype, device=z.device)[:, None, None]
        return z * std + mean

    def decode_output_shape(self, input_shape, reference=None, **kwargs):
        b, _, t, h, w = input_shape
        if reference is not None:
            return (b, 3, reference.shape[0], reference.shape[1], reference.shape[2])
        return (b, 3, max(1, 4 * t - 3), h * 8, w * 8)

    def encode(self, video: torch.Tensor, device=None) -> torch.Tensor:
        """Stream-encode [B, 3, T, H, W] in [-1, 1] -> raw FC latent [B, 16, n_lat, H/8, W/8]."""
        dev = device if device is not None else video.device
        t_in = video.shape[2]
        n_lat = vovr_nlatent(t_in)
        count = n_lat * 4 - 3
        pad_h = (-video.shape[3]) % 16
        pad_w = (-video.shape[4]) % 16

        stream = _SeqStream(self.encoder)
        pbar = comfy.utils.ProgressBar(count) if count > 1 else None
        zs = []
        for idx in range(count):
            comfy.model_management.throw_exception_if_processing_interrupted()
            f = video[:, :, min(idx, t_in - 1)].to(device=dev)
            if pad_h or pad_w:
                f = F.pad(f, (0, pad_w, 0, pad_h), mode="reflect")
            x = (f + 1.0) * 0.5
            reps = self.frames_to_trim + 1 if idx == 0 else 1
            for _ in range(reps):
                for z in stream.push(x):
                    zs.append(self.denorm(z).to(device=comfy.model_management.intermediate_device()))
            if pbar is not None:
                pbar.update(1)
        for z in stream.flush():
            zs.append(self.denorm(z).to(device=comfy.model_management.intermediate_device()))
        return torch.stack(zs, dim=2)

    def encode_tiled(self, video: torch.Tensor, tile_x: int = 512, tile_y: int = 512,
                     overlap: int = 64, device=None, **kwargs) -> torch.Tensor:
        """Spatially tiled encode preserving VOVR's exact temporal latent count and 16-aligned geometry."""
        tile = max(128, (min(tile_x, tile_y) // 16) * 16)
        ov = min((overlap // 16) * 16, tile - 16)
        b, _, t_in, h_in, w_in = video.shape
        grid = VOVRGrid((t_in, h_in, w_in), tile, ov)
        n_lat = vovr_nlatent(t_in)
        out_dev = comfy.model_management.intermediate_device()
        accum = torch.zeros((b, self.latent_channels, n_lat, grid.h // 8, grid.w // 8), device=out_dev, dtype=torch.float32)
        weights = torch.zeros((grid.h // 8, grid.w // 8), device=out_dev, dtype=torch.float32)
        for ij in grid.coords:
            y, x = grid.region(ij, 1)
            ly, lx = grid.region(ij, 8)
            weight = grid.weight(ij, 8).to(device=out_dev)
            weights[ly, lx] += weight
            tile_h, tile_w = y.stop - y.start, x.stop - x.start
            crop = video[:, :, :, y.start:min(y.stop, h_in), x.start:min(x.stop, w_in)]
            pad_h = tile_h - crop.shape[3]
            pad_w = tile_w - crop.shape[4]
            if pad_h or pad_w:
                c_in = crop.shape[1]
                pad_mode = "reflect" if pad_h < crop.shape[3] and pad_w < crop.shape[4] else "replicate"
                crop = F.pad(
                    crop.transpose(1, 2).reshape(b * t_in, c_in, crop.shape[3], crop.shape[4]),
                    (0, pad_w, 0, pad_h),
                    mode=pad_mode,
                ).reshape(b, t_in, c_in, tile_h, tile_w).transpose(1, 2)
            z_tile = self.encode(crop, device=device)
            accum[:, :, :, ly, lx] += z_tile.to(device=out_dev, dtype=torch.float32) * weight
        return accum.div_(weights)

    def decode(self, latent: torch.Tensor, reference=None, output_buffer=None, **kwargs) -> torch.Tensor:
        """Stream-decode raw FC latent [B, 16, T, h, w] -> [B, 3, t_out, h_out, w_out] in [-1, 1]."""
        b, _, t_lat, lh, lw = latent.shape
        t_out = reference.shape[0] if reference is not None else max(1, 4 * t_lat - 3)
        h_out = reference.shape[1] if reference is not None else lh * 8
        w_out = reference.shape[2] if reference is not None else lw * 8

        stream = _SeqStream(self.decoder)
        out_dev = comfy.model_management.intermediate_device()
        out_frames = None if output_buffer is not None else []
        n_out = 0
        seen = 0

        def _emit(f: torch.Tensor):
            nonlocal n_out, seen
            n_out += 1
            if n_out > self.frames_to_trim and seen < t_out:
                frame = (f[:, :, :h_out, :w_out] * 2.0 - 1.0).clamp(-1.0, 1.0)
                if output_buffer is not None:
                    output_buffer[:, :, seen].copy_(frame.to(device=output_buffer.device, dtype=output_buffer.dtype))
                else:
                    out_frames.append(frame.to(device=out_dev))
                seen += 1

        for idx in range(t_lat):
            comfy.model_management.throw_exception_if_processing_interrupted()
            for f in stream.push(self.norm(latent[:, :, idx])):
                _emit(f)
        for f in stream.flush():
            _emit(f)

        if seen != t_out:
            raise ValueError(f"TAE-bi decode emitted {seen} frames; expected {t_out}.")
        if output_buffer is not None:
            return output_buffer
        return torch.stack(out_frames, dim=2)

    def decode_tiled(self, latent: torch.Tensor, tile_x: int = 32, tile_y: int = 32, overlap: int = 8,
                     reference=None, tile_size: int | None = None, tile_overlap: int | None = None, **kwargs) -> torch.Tensor:
        b, _, t_lat, lh, lw = latent.shape
        t_out = reference.shape[0] if reference is not None else max(1, 4 * t_lat - 3)
        h_out = reference.shape[1] if reference is not None else lh * 8
        w_out = reference.shape[2] if reference is not None else lw * 8
        if lh * 8 < h_out or lw * 8 < w_out:
            raise ValueError(f"TAE-bi latent spatial size {(lh, lw)} is too small for target {(h_out, w_out)}.")
        px_tile = max(128, (min(tile_x, tile_y) * 8 // 16) * 16)
        if tile_size is not None:
            px_tile = max(128, min(px_tile, tile_size))
        px_ov = min(((overlap * 8) // 16) * 16, px_tile - 16)
        if tile_overlap is not None:
            px_ov = min(px_ov, tile_overlap)
        grid = VOVRGrid((t_out, h_out, w_out), px_tile, px_ov)
        pad_lh = max(0, grid.h // 8 - lh)
        pad_lw = max(0, grid.w // 8 - lw)
        if pad_lh or pad_lw:
            latent = F.pad(latent, (0, pad_lw, 0, pad_lh, 0, 0), mode="replicate")
        out_dev = comfy.model_management.intermediate_device()
        accum = torch.zeros((b, 3, t_out, grid.h, grid.w), device=out_dev, dtype=torch.float32)
        weights = torch.zeros((grid.h, grid.w), device=out_dev, dtype=torch.float32)
        for ij in grid.coords:
            ly, lx = grid.region(ij, 8)
            y, x = grid.region(ij, 1)
            weight = grid.weight(ij, 1).to(device=out_dev)
            weights[y, x] += weight
            tile_out = self.decode(latent[..., ly, lx].contiguous())
            if tile_out.shape[2] < t_out:
                raise ValueError(f"TAE-bi tiled decode emitted {tile_out.shape[2]} frames; expected {t_out}.")
            accum[:, :, :, y, x] += tile_out[:, :, :t_out].to(device=out_dev, dtype=torch.float32) * weight
        return accum.div_(weights).clamp_(-1.0, 1.0)[:, :, :, :h_out, :w_out]


def _fold_lq(frames: torch.Tensor, fs: int) -> torch.Tensor:
    m, ft, c, h, w = frames.shape
    x = frames.reshape(m, ft, c, h // fs, fs, w // fs, fs).permute(0, 2, 1, 4, 6, 3, 5)
    return x.reshape(m, c * ft * fs * fs, h // fs, w // fs)


class _InjState:
    def __init__(self, model, idx: int, get_q):
        self.model = model
        self.idx = idx
        self.get_q = get_q
        self.k = 0

    def push(self, x):
        ft = _LR_INJECT[self.idx][0]
        frames = torch.stack([self.get_q(self.k * ft + j) for j in range(ft)], dim=1)
        self.k += 1
        return [self.model.inject(self.idx, x, frames)]

    def flush(self):
        return []


class _TileReferenceCache:
    """Two-window LRU cache per tile so LRDec never stages the full high-res video on GPU."""

    def __init__(self, images: torch.Tensor, y: slice, x: slice, device, dtype):
        self.images = images[:, y, x, :3]
        self.device = device
        self.dtype = dtype
        h, w = y.stop - y.start, x.stop - x.start
        self.pad = (0, w - self.images.shape[2], 0, h - self.images.shape[1])
        self.batch = max(1, min(16, (24 << 20) // max(1, h * w * 3 * 2)))
        self.windows: OrderedDict[int, torch.Tensor] = OrderedDict()

    def __call__(self, index: int) -> torch.Tensor:
        index = min(index, len(self.images) - 1)
        key, offset = divmod(index, self.batch)
        if key not in self.windows:
            comfy.model_management.throw_exception_if_processing_interrupted()
            if len(self.windows) >= 2:
                self.windows.popitem(last=False)
            start = key * self.batch
            crop = self.images[start:start + self.batch].contiguous()
            tile = crop.to(self.device, dtype=torch.float32).movedim(-1, 1)
            if any(self.pad):
                tile = F.pad(tile, self.pad, mode="reflect")
            self.windows[key] = tile.to(dtype=self.dtype)
        self.windows.move_to_end(key)
        return self.windows[key][offset:offset + 1]


class LRCondDecoder(nn.Module):
    """LR-conditioned fast super decoder for VOVR-Fast (lrdec_4k_ema)."""

    comfy_has_chunked_io = True

    def __init__(self, dec_lookahead: str = "stage2"):
        super().__init__()
        base = TAEBi(dec_lookahead=dec_lookahead, super_decoder=True)
        self.decoder = base.decoder
        self.register_buffer("latent_mean", base.latent_mean.clone())
        self.register_buffer("latent_std", base.latent_std.clone())
        self.frames_to_trim = base.frames_to_trim
        self.cond = nn.ModuleDict()
        for idx, (ft, fs) in _LR_INJECT.items():
            conv = self.decoder[idx]
            self.cond[str(idx)] = ops.Conv2d(3 * ft * fs * fs, conv.out_channels, conv.kernel_size, padding=conv.padding, bias=False)

    def norm(self, z: torch.Tensor) -> torch.Tensor:
        mean = comfy.model_management.cast_to(self.latent_mean, dtype=z.dtype, device=z.device)[:, None, None]
        std = comfy.model_management.cast_to(self.latent_std, dtype=z.dtype, device=z.device)[:, None, None]
        return (z - mean) / std

    def inject(self, idx: int, x: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        return self.decoder[idx](x) + self.cond[str(idx)](_fold_lq(frames, _LR_INJECT[idx][1]))

    def decode_output_shape(self, input_shape, reference=None, **kwargs):
        if reference is None:
            raise ValueError("LRCondDecoder (lrdec_4k_ema) requires the resized reference images; decode with VOVR Decode.")
        t, h, w = reference.shape[:3]
        return (input_shape[0], 3, t, h, w)

    def decode(self, latent: torch.Tensor, reference=None, output_buffer=None,
               tile_size: int = 512, tile_overlap: int = 128, **kwargs) -> torch.Tensor:
        """Tile-cached streaming decode returning [B, 3, T, H, W] in [0, 1]."""
        if reference is None:
            raise ValueError("LRCondDecoder (lrdec_4k_ema) requires the resized reference images; decode with VOVR Decode.")
        t, h, w = reference.shape[:3]
        b, _, _, lh, lw = latent.shape
        if lh * 8 < h or lw * 8 < w:
            raise ValueError(f"LRDec latent spatial size {(lh, lw)} is too small for reference {(h, w)}.")
        device, dtype = latent.device, latent.dtype
        grid = VOVRGrid((t, h, w), tile_size, tile_overlap)
        pad_lh = max(0, grid.h // 8 - lh)
        pad_lw = max(0, grid.w // 8 - lw)
        if pad_lh or pad_lw:
            latent = F.pad(latent, (0, pad_lw, 0, pad_lh, 0, 0), mode="replicate")

        out_dev = comfy.model_management.intermediate_device()
        out_buf = output_buffer
        if out_buf is None:
            out_buf = torch.empty((b, 3, t, h, w), device=out_dev, dtype=torch.float32)

        accum = torch.zeros((b, 3, t, grid.h, grid.w), device=out_dev, dtype=torch.float32)
        weights = torch.zeros((grid.h, grid.w), device=out_dev, dtype=torch.float32)
        pbar = comfy.utils.ProgressBar(t * len(grid.coords))

        for ij in grid.coords:
            comfy.model_management.throw_exception_if_processing_interrupted()
            ly, lx = grid.region(ij, 8)
            y, x = grid.region(ij, 1)
            weight = grid.weight(ij, 1).to(device=out_dev)
            weights[y, x] += weight

            ref_cache = _TileReferenceCache(reference, y, x, device, dtype)

            def get_q(padded_index: int) -> torch.Tensor:
                q = ref_cache(max(padded_index - self.frames_to_trim, 0))
                return q.expand(b, -1, -1, -1) if b > 1 else q

            stream = _SeqStream(self.decoder)
            for idx in _LR_INJECT:
                stream.states[idx] = _InjState(self, idx, get_q)

            z_tile = latent[..., ly, lx].contiguous()
            n_out = 0
            seen = 0
            for lat_idx in range(z_tile.shape[2]):
                comfy.model_management.throw_exception_if_processing_interrupted()
                for f in stream.push(self.norm(z_tile[:, :, lat_idx])):
                    n_out += 1
                    if n_out > self.frames_to_trim and seen < t:
                        accum[:, :, seen, y, x] += f.float().clamp(0.0, 1.0).to(accum.device) * weight
                        seen += 1
                        pbar.update(1)
            for f in stream.flush():
                n_out += 1
                if n_out > self.frames_to_trim and seen < t:
                    accum[:, :, seen, y, x] += f.float().clamp(0.0, 1.0).to(accum.device) * weight
                    seen += 1
                    pbar.update(1)
            if seen != t:
                raise ValueError(f"LRDec decode emitted {seen} frames; reference has {t}.")

        accum.div_(weights).clamp_(0.0, 1.0)
        out_buf.copy_(accum[:, :, :, :h, :w].to(device=out_buf.device, dtype=out_buf.dtype))
        return out_buf

    def decode_tiled(self, latent: torch.Tensor, tile_x: int = 32, tile_y: int = 32, overlap: int = 8,
                     reference=None, tile_size: int | None = None, tile_overlap: int | None = None, **kwargs) -> torch.Tensor:
        px_tile = max(128, (min(tile_x, tile_y) * 8 // 16) * 16)
        if tile_size is not None:
            px_tile = max(128, min(px_tile, tile_size))
        px_ov = min(((overlap * 8) // 16) * 16, px_tile - 16)
        if tile_overlap is not None:
            px_ov = min(px_ov, tile_overlap)
        return self.decode(latent, reference=reference, tile_size=px_tile, tile_overlap=px_ov)


# ---------------------------------------------------------------------------
# Future-Cache Wan VAE (fcvae_ema)
# ---------------------------------------------------------------------------
def _per_frame(mod, x: torch.Tensor) -> torch.Tensor:
    b, c, t, h, w = x.shape
    y = mod(x.transpose(1, 2).reshape(b * t, c, h, w))
    return y.reshape(b, t, *y.shape[1:]).transpose(1, 2)


class _VOVRVaeRMSNorm(nn.Module):
    def __init__(self, dim: int, images: bool = False):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.empty(dim, *([1] * (2 if images else 3))))

    def forward(self, x):
        gamma = comfy.model_management.cast_to(self.gamma, dtype=x.dtype, device=x.device)
        return F.normalize(x, dim=1) * self.scale * gamma


class _NearestUp2x(nn.Module):
    def forward(self, x):
        return F.interpolate(x.float(), scale_factor=2.0, mode="nearest-exact").type_as(x)


class _BiConv3d(ops.Conv3d):
    """Centred 3D conv with a future-masked frame-0 boundary."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__(in_dim, out_dim, 3, padding=(0, 1, 1))

    def first_frame(self, frame: torch.Tensor) -> torch.Tensor:
        zero = torch.zeros_like(frame)
        return super().forward(torch.cat((zero, frame, zero), dim=2))

    def window(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x)

    def stream(self):
        return _BiConvStream(self)


class _BiConvStream:
    def __init__(self, conv: _BiConv3d):
        self.conv = conv
        self.left = None
        self.pending = None
        self.seen_first = False

    def push(self, frame):
        if not self.seen_first:
            self.seen_first = True
            self.left = frame
            return [self.conv.first_frame(frame)]
        if self.pending is None:
            self.pending = frame
            return []
        return [self._emit(frame)]

    def _emit(self, right):
        left = torch.zeros_like(self.pending) if self.left is None else self.left
        out = self.conv.window(torch.cat((left, self.pending, right), dim=2))
        self.left, self.pending = self.pending, right
        return out

    def flush(self):
        if self.pending is None:
            self.left = None
            self.seen_first = False
            return []
        out = self._emit(torch.zeros_like(self.pending))
        self.left = self.pending = None
        self.seen_first = False
        return [out]


class _FCResidualBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.norm1 = _VOVRVaeRMSNorm(in_dim)
        self.conv1 = _BiConv3d(in_dim, out_dim)
        self.norm2 = _VOVRVaeRMSNorm(out_dim)
        self.conv2 = _BiConv3d(out_dim, out_dim)
        self.conv_shortcut = ops.Conv3d(in_dim, out_dim, 1) if in_dim != out_dim else nn.Identity()

    def stream(self):
        return _FCResStream(self)


class _FCResStream:
    def __init__(self, block: _FCResidualBlock):
        self.block = block
        self.conv1 = block.conv1.stream()
        self.conv2 = block.conv2.stream()
        self.shortcuts = []

    def push(self, frame):
        self.shortcuts.append(self.block.conv_shortcut(frame))
        return self._after_conv1(self.conv1.push(F.silu(self.block.norm1(frame))))

    def flush(self):
        outs = self._after_conv1(self.conv1.flush())
        outs += [r + self.shortcuts.pop(0) for r in self.conv2.flush()]
        return outs

    def _after_conv1(self, frames):
        outs = []
        for f in frames:
            outs += [r + self.shortcuts.pop(0) for r in self.conv2.push(F.silu(self.block.norm2(f)))]
        return outs


class _FCAttentionBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.comfy_attention = ComfyAttention()
        self.norm = _VOVRVaeRMSNorm(dim, images=True)
        self.to_qkv = ops.Conv2d(dim, dim * 3, 1)
        self.proj = ops.Conv2d(dim, dim, 1)

    def _attend(self, x):
        n, c, h, w = x.shape
        qkv = self.to_qkv(self.norm(x)).reshape(n, c * 3, h * w).transpose(1, 2).contiguous()
        q, k, v = qkv.chunk(3, dim=-1)
        y = optimized_attention(
            AttentionTensorContainer(q),
            AttentionTensorContainer(k),
            AttentionTensorContainer(v),
            heads=1,
            preferred_attention=self.comfy_attention,
        )
        return self.proj(y.transpose(1, 2).reshape(n, c, h, w))

    def forward(self, x):
        return _per_frame(self._attend, x) + x

    def stream(self):
        return _FrameState(self)


class _FCSpatialDown(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), ops.Conv2d(dim, dim, 3, stride=2))

    def forward(self, x):
        return _per_frame(self.resample, x)

    def stream(self):
        return _FrameState(self)


class _FCSpatialUp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(_NearestUp2x(), ops.Conv2d(dim, dim // 2, 3, padding=1))

    def forward(self, x):
        return _per_frame(self.resample, x)

    def stream(self):
        return _FrameState(self)


class _FCTemporalDown(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(nn.ZeroPad2d((0, 1, 0, 1)), ops.Conv2d(dim, dim, 3, stride=2))
        self.time_conv = ops.Conv3d(dim, dim, (3, 1, 1), stride=(2, 1, 1))

    def stream(self):
        return _FCTemporalDownStream(self)


class _FCTemporalDownStream:
    def __init__(self, down: _FCTemporalDown):
        self.down = down
        self.window = []

    def push(self, frame):
        frame = _per_frame(self.down.resample, frame)
        first = not self.window
        self.window.append(frame)
        if first:
            return [frame]
        if len(self.window) < 3:
            return []
        out = self.down.time_conv(torch.cat(self.window, dim=2))
        self.window = self.window[-1:]
        return [out]

    def flush(self):
        self.window = []
        return []


class _FCTemporalUp(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resample = nn.Sequential(_NearestUp2x(), ops.Conv2d(dim, dim // 2, 3, padding=1))
        self.time_conv = ops.Conv3d(dim, dim * 2, (3, 1, 1))

    def stream(self):
        return _FCTemporalUpStream(self)


class _FCTemporalUpStream:
    def __init__(self, up: _FCTemporalUp):
        self.up = up
        self.left = None
        self.pending = None

    def push(self, frame):
        if self.left is None:
            self.left = frame
            return [_per_frame(self.up.resample, frame)]
        if self.pending is None:
            self.pending = frame
            return []
        return self._emit(frame)

    def _emit(self, right):
        y = self.up.time_conv(torch.cat((self.left, self.pending, right), dim=2))
        c = self.pending.shape[1]
        outs = [_per_frame(self.up.resample, y[:, :c]), _per_frame(self.up.resample, y[:, c:])]
        self.left, self.pending = self.pending, right
        return outs

    def flush(self):
        outs = [] if self.pending is None else self._emit(torch.zeros_like(self.pending))
        self.left = self.pending = None
        return outs


class _FCMidBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.resnets = nn.ModuleList([_FCResidualBlock(dim, dim), _FCResidualBlock(dim, dim)])
        self.attentions = nn.ModuleList([_FCAttentionBlock(dim)])

    def layers(self):
        return [self.resnets[0], self.attentions[0], self.resnets[1]]


class _FCUpBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_res_blocks: int, upsampler):
        super().__init__()
        self.resnets = nn.ModuleList(
            _FCResidualBlock(in_dim if i == 0 else out_dim, out_dim) for i in range(num_res_blocks + 1)
        )
        self.upsamplers = nn.ModuleList([upsampler]) if upsampler is not None else None

    def layers(self):
        return [*self.resnets, *(self.upsamplers or [])]


class _FCCoderStream:
    def __init__(self, layers):
        self.states = [layer.stream() for layer in layers]

    def _feed(self, start: int, frames):
        for st in self.states[start:]:
            if not frames:
                break
            frames = [y for f in frames for y in st.push(f)]
        return frames

    def push(self, frame):
        return self._feed(0, [frame])

    def flush(self):
        out = []
        for i, st in enumerate(self.states):
            out += self._feed(i + 1, st.flush())
        return out


class _FCEncoder(nn.Module):
    def __init__(self, in_channels: int, dim: int, z_dim: int, dim_mult, num_res_blocks: int, temporal_downsample):
        super().__init__()
        dims = [dim * m for m in (1, *dim_mult)]
        self.conv_in = _BiConv3d(in_channels, dims[0])
        self.down_blocks = nn.ModuleList()
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            for _ in range(num_res_blocks):
                self.down_blocks.append(_FCResidualBlock(in_dim, out_dim))
                in_dim = out_dim
            if i < len(dim_mult) - 1:
                self.down_blocks.append((_FCTemporalDown if temporal_downsample[i] else _FCSpatialDown)(out_dim))
        self.mid_block = _FCMidBlock(out_dim)
        self.norm_out = _VOVRVaeRMSNorm(out_dim)
        self.conv_out = _BiConv3d(out_dim, z_dim)

    def layers(self):
        return [self.conv_in, *self.down_blocks, *self.mid_block.layers(),
                _FrameFnLayer(lambda x: F.silu(self.norm_out(x))), self.conv_out]


class _FCDecoder(nn.Module):
    def __init__(self, out_channels: int, dim: int, z_dim: int, dim_mult, num_res_blocks: int, temporal_upsample):
        super().__init__()
        dims = [dim * m for m in (dim_mult[-1], *reversed(dim_mult))]
        self.conv_in = _BiConv3d(z_dim, dims[0])
        self.mid_block = _FCMidBlock(dims[0])
        self.up_blocks = nn.ModuleList()
        for i, (in_dim, out_dim) in enumerate(zip(dims[:-1], dims[1:])):
            if i > 0:
                in_dim //= 2
            upsampler = None
            if i < len(dim_mult) - 1:
                upsampler = (_FCTemporalUp if temporal_upsample[i] else _FCSpatialUp)(out_dim)
            self.up_blocks.append(_FCUpBlock(in_dim, out_dim, num_res_blocks, upsampler))
        self.norm_out = _VOVRVaeRMSNorm(out_dim)
        self.conv_out = _BiConv3d(out_dim, out_channels)

    def layers(self):
        return [self.conv_in, *self.mid_block.layers(),
                *(layer for block in self.up_blocks for layer in block.layers()),
                _FrameFnLayer(lambda x: F.silu(self.norm_out(x))), self.conv_out]


class _FrameFnLayer:
    def __init__(self, fn):
        self.fn = fn

    def stream(self):
        return _FrameState(self.fn)


class FutureCacheWanVAE(nn.Module):
    """Future-Cache BiVAE (fcvae_ema) for high-detail VOVR-Fast encode/decode."""

    comfy_has_chunked_io = True
    comfy_has_chunked_encode_tiled = True

    def __init__(
        self,
        base_dim: int = 96,
        z_dim: int = 16,
        dim_mult: tuple[int, ...] = (1, 2, 4, 4),
        num_res_blocks: int = 2,
        temporal_downsample: tuple[bool, ...] = (False, True, True),
        in_channels: int = 3,
        out_channels: int = 3,
    ):
        super().__init__()
        self.encoder = _FCEncoder(in_channels, base_dim, z_dim, dim_mult, num_res_blocks, temporal_downsample)
        self.decoder = _FCDecoder(out_channels, base_dim, z_dim, dim_mult, num_res_blocks, list(reversed(temporal_downsample)))

    def decode_output_shape(self, input_shape, reference=None, **kwargs):
        b, _, t, h, w = input_shape
        if reference is not None:
            return (b, 3, reference.shape[0], reference.shape[1], reference.shape[2])
        return (b, 3, max(1, 4 * t - 3), h * 8, w * 8)

    def encode(self, video: torch.Tensor, device=None) -> torch.Tensor:
        dev = device if device is not None else video.device
        t_in = video.shape[2]
        n_lat = vovr_nlatent(t_in)
        count = n_lat * 4 - 3
        pad_h = (-video.shape[3]) % 16
        pad_w = (-video.shape[4]) % 16

        stream = _FCCoderStream(self.encoder.layers())
        zs = []
        for idx in range(count):
            comfy.model_management.throw_exception_if_processing_interrupted()
            f = video[:, :, min(idx, t_in - 1):min(idx, t_in - 1) + 1].to(device=dev)
            if pad_h or pad_w:
                f = F.pad(f.squeeze(2), (0, pad_w, 0, pad_h), mode="reflect").unsqueeze(2)
            for z in stream.push(f):
                zs.append(z.to(device=comfy.model_management.intermediate_device()))
        for z in stream.flush():
            zs.append(z.to(device=comfy.model_management.intermediate_device()))
        return torch.cat(zs, dim=2)

    def encode_tiled(self, video: torch.Tensor, tile_x: int = 512, tile_y: int = 512,
                     overlap: int = 64, device=None, **kwargs) -> torch.Tensor:
        tile = max(128, (min(tile_x, tile_y) // 16) * 16)
        ov = min((overlap // 16) * 16, tile - 16)
        b, _, t_in, h_in, w_in = video.shape
        grid = VOVRGrid((t_in, h_in, w_in), tile, ov)
        n_lat = vovr_nlatent(t_in)
        z_dim = int(self.encoder.conv_out.out_channels)
        out_dev = comfy.model_management.intermediate_device()
        accum = torch.zeros((b, z_dim, n_lat, grid.h // 8, grid.w // 8), device=out_dev, dtype=torch.float32)
        weights = torch.zeros((grid.h // 8, grid.w // 8), device=out_dev, dtype=torch.float32)
        for ij in grid.coords:
            y, x = grid.region(ij, 1)
            ly, lx = grid.region(ij, 8)
            weight = grid.weight(ij, 8).to(device=out_dev)
            weights[ly, lx] += weight
            tile_h, tile_w = y.stop - y.start, x.stop - x.start
            crop = video[:, :, :, y.start:min(y.stop, h_in), x.start:min(x.stop, w_in)]
            pad_h = tile_h - crop.shape[3]
            pad_w = tile_w - crop.shape[4]
            if pad_h or pad_w:
                c_in = crop.shape[1]
                pad_mode = "reflect" if pad_h < crop.shape[3] and pad_w < crop.shape[4] else "replicate"
                crop = F.pad(
                    crop.transpose(1, 2).reshape(b * t_in, c_in, crop.shape[3], crop.shape[4]),
                    (0, pad_w, 0, pad_h),
                    mode=pad_mode,
                ).reshape(b, t_in, c_in, tile_h, tile_w).transpose(1, 2)
            z_tile = self.encode(crop, device=device)
            accum[:, :, :, ly, lx] += z_tile.to(device=out_dev, dtype=torch.float32) * weight
        return accum.div_(weights)

    def decode(self, latent: torch.Tensor, reference=None, output_buffer=None,
               tile_size: int = 0, tile_overlap: int = 128, **kwargs) -> torch.Tensor:
        b, _, t_lat, lh, lw = latent.shape
        t_out = reference.shape[0] if reference is not None else max(1, 4 * t_lat - 3)
        h_out = reference.shape[1] if reference is not None else lh * 8
        w_out = reference.shape[2] if reference is not None else lw * 8
        if lh * 8 < h_out or lw * 8 < w_out:
            raise ValueError(f"FC-VAE latent spatial size {(lh, lw)} is too small for target {(h_out, w_out)}.")

        out_dev = comfy.model_management.intermediate_device()
        out_buf = output_buffer
        if out_buf is None:
            out_buf = torch.empty((b, 3, t_out, h_out, w_out), device=out_dev, dtype=torch.float32)

        if tile_size and (lh * 8 > tile_size or lw * 8 > tile_size):
            grid = VOVRGrid((t_out, h_out, w_out), tile_size, tile_overlap)
            pad_lh = max(0, grid.h // 8 - lh)
            pad_lw = max(0, grid.w // 8 - lw)
            if pad_lh or pad_lw:
                latent = F.pad(latent, (0, pad_lw, 0, pad_lh, 0, 0), mode="replicate")
            accum = torch.zeros((b, 3, t_out, grid.h, grid.w), device=out_dev, dtype=torch.float32)
            weights = torch.zeros((grid.h, grid.w), device=out_dev, dtype=torch.float32)
            pbar = comfy.utils.ProgressBar(t_out * len(grid.coords))
            for ij in grid.coords:
                ly, lx = grid.region(ij, 8)
                y, x = grid.region(ij, 1)
                weight = grid.weight(ij, 1).to(device=out_dev)
                weights[y, x] += weight
                stream = _FCCoderStream(self.decoder.layers())
                z_tile = latent[..., ly, lx].contiguous()
                seen = 0
                for idx in range(t_lat):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    for f in stream.push(z_tile[:, :, idx:idx + 1]):
                        if seen < t_out:
                            accum[:, :, seen, y, x] += f[:, :, 0].float().clamp(-1.0, 1.0).to(accum.device) * weight
                            seen += 1
                            pbar.update(1)
                for f in stream.flush():
                    if seen < t_out:
                        accum[:, :, seen, y, x] += f[:, :, 0].float().clamp(-1.0, 1.0).to(accum.device) * weight
                        seen += 1
                        pbar.update(1)
                if seen != t_out:
                    raise ValueError(f"FC-VAE decode emitted {seen} frames; expected {t_out}.")
            accum.div_(weights).clamp_(-1.0, 1.0)
            out_buf.copy_(accum[:, :, :, :h_out, :w_out].to(device=out_buf.device, dtype=out_buf.dtype))
            return out_buf

        stream = _FCCoderStream(self.decoder.layers())
        seen = 0
        for idx in range(t_lat):
            comfy.model_management.throw_exception_if_processing_interrupted()
            for f in stream.push(latent[:, :, idx:idx + 1]):
                if seen < t_out:
                    out_buf[:, :, seen].copy_(f[:, :, 0, :h_out, :w_out].clamp(-1.0, 1.0).to(device=out_buf.device, dtype=out_buf.dtype))
                    seen += 1
        for f in stream.flush():
            if seen < t_out:
                out_buf[:, :, seen].copy_(f[:, :, 0, :h_out, :w_out].clamp(-1.0, 1.0).to(device=out_buf.device, dtype=out_buf.dtype))
                seen += 1
        if seen != t_out:
            raise ValueError(f"FC-VAE decode emitted {seen} frames; expected {t_out}.")
        return out_buf

    def decode_tiled(self, latent: torch.Tensor, tile_x: int = 32, tile_y: int = 32, overlap: int = 8,
                     reference=None, tile_size: int | None = None, tile_overlap: int | None = None, **kwargs) -> torch.Tensor:
        px_tile = max(128, (min(tile_x, tile_y) * 8 // 16) * 16)
        if tile_size is not None:
            px_tile = max(128, min(px_tile, tile_size))
        px_ov = min(((overlap * 8) // 16) * 16, px_tile - 16)
        if tile_overlap is not None:
            px_ov = min(px_ov, tile_overlap)
        return self.decode(latent, reference=reference, tile_size=px_tile, tile_overlap=px_ov)
