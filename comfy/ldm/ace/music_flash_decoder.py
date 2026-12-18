"""Spectral decoder for ACE Music Flash, using the release's folded Snake parameters."""

import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

import comfy.ops
import comfy.utils


class FoldedSnake(nn.Module):
    def __init__(self, width, channelwise=False):
        super().__init__()
        self.register_buffer("alpha", torch.empty(width))
        self.register_buffer("inverse_beta", torch.empty(width))
        self.shape = (1, -1, 1) if channelwise else (1, 1, 1, -1)

    def forward(self, x):
        y = x * comfy.ops.cast_to_input(self.alpha, x, copy=False).view(self.shape)
        return y.sin_().square_().mul_(comfy.ops.cast_to_input(self.inverse_beta, x, copy=False).view(self.shape)).add_(x)


class Bottleneck(nn.Module):
    def __init__(self, ops):
        super().__init__()
        self.act = FoldedSnake(128, True)
        self.act2 = FoldedSnake(8192, True)
        self.conv1 = ops.Conv1d(128, 8192, 1)
        self.conv2 = ops.Conv1d(8192, 8192, 1)
        self.shortcut = ops.Conv1d(128, 8192, 1)

    def forward(self, x):
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


class SpectralBlock(nn.Module):
    def __init__(self, cin, cout, bins, stride, ops):
        super().__init__()
        kernel = tuple(max(3, 2 * s) for s in stride)
        padding = tuple((k - s) // 2 for k, s in zip(kernel, stride))
        self.stride = stride
        self.act = FoldedSnake(bins)
        self.conv1 = ops.Conv2d(cin, cout, 3, padding=1)
        self.transposed_conv = ops.ConvTranspose2d(cout, cout, kernel, stride=stride, padding=padding)
        self.projection = ops.Conv2d(cin, cout, 1)

    def forward(self, x):
        shortcut = self.projection(x)
        if self.stride != (1, 1):
            shortcut = F.interpolate(shortcut, scale_factor=self.stride, mode="nearest")
        return self.transposed_conv(self.act(self.conv1(self.act(x)))) + shortcut


class AceMusicFlashDecoder(nn.Module):
    def __init__(self, operations):
        super().__init__()
        self.bottleneck_block = Bottleneck(operations)
        self.pre_split_block = SpectralBlock(1024, 2048, 8, (1, 1), operations)
        self.decoder_stream = nn.Sequential(*[
            SpectralBlock(cin, cout, bins, stride, operations) for cin, cout, bins, stride in (
                (1024, 1024, 8, (2, 2)), (1024, 512, 16, (2, 2)), (512, 512, 32, (1, 2)),
                (512, 512, 64, (1, 2)), (512, 256, 128, (1, 4)), (256, 256, 512, (1, 2)),
                (256, 128, 1024, (1, 2)))])
        self.output_conv = operations.Conv2d(128, 2, 7, padding=3)

    def decode_chunk(self, z, window):
        b, _, frames = z.shape
        h = self.bottleneck_block(z).reshape(b, 1024, 8, frames).transpose(2, 3)
        audio = []
        for channel in self.pre_split_block(h.contiguous(memory_format=torch.channels_last)).chunk(2, dim=1):
            channel = channel.contiguous(memory_format=torch.channels_last)
            real, imag = self.output_conv(self.decoder_stream(channel)).float().unbind(1)
            spec = F.pad(torch.complex(real, imag).transpose(1, 2), (0, 0, 0, 1))
            audio.append(torch.istft(spec, 4096, 480, window=window, length=frames * 1920 + 240)[:, :frames * 1920])
        return torch.stack(audio, dim=1)

    def decode(self, z):
        window = torch.hann_window(4096, device=z.device, dtype=torch.float32)
        last = max(0, z.shape[-1] - 128)
        pieces = []
        position = 0
        starts = [*range(0, last, 96), last]
        for start in tqdm(starts, desc="ACE Music Flash VAE decode", unit="chunk", disable=not comfy.utils.PROGRESS_BAR_ENABLED):
            end = min(start + 128, z.shape[-1])
            stable = end if start == last else end - 16
            audio = self.decode_chunk(z[:, :, start:end], window)
            pieces.append(audio[:, :, (position - start) * 1920:(stable - start) * 1920])
            position = stable
        return torch.cat(pieces, dim=-1)
