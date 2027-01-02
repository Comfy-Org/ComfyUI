import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import comfy.model_prefetch
import comfy.ops
from .whisper import WhisperFeatureExtractor, EncoderLayer


def sinusoids(length, channels, device):
    log_timescale_increment = math.log(10000) / (channels // 2 - 1)
    inv_timescales = torch.exp(-log_timescale_increment * torch.arange(channels // 2, device=device, dtype=torch.float32))
    scaled_time = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv_timescales[None, :]
    return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)


class Qwen25OmniAudioEncoder(nn.Module):
    """Audio tower of the Qwen2.5-Omni Thinker: a Whisper encoder attending within 2 s windows, pooled to 25 tokens/s."""

    def __init__(self, n_mels=128, n_state=1280, n_head=20, n_layer=32, output_dim=3584, n_window=100, dtype=None, device=None, operations=None):
        super().__init__()
        self.n_window = n_window
        self.feature_extractor = WhisperFeatureExtractor(n_mels=n_mels, chunk_length=300, device=device)
        self.conv1 = operations.Conv1d(n_mels, n_state, kernel_size=3, padding=1, dtype=dtype, device=device)
        self.conv2 = operations.Conv1d(n_state, n_state, kernel_size=3, stride=2, padding=1, dtype=dtype, device=device)
        self.layers = nn.ModuleList([EncoderLayer(n_state, n_head, n_state * 4, dtype=dtype, device=device, operations=operations) for _ in range(n_layer)])
        self.ln_post = operations.LayerNorm(n_state, dtype=dtype, device=device)
        self.proj = operations.Linear(n_state, output_dim, dtype=dtype, device=device)

    def forward(self, audio):
        # the extractor pads to 300 s, as the reference does; longer speech goes 300 s at a time, a whole number of windows
        n = self.feature_extractor.n_samples
        # The stride-2 convolution and pooling need at least three mel frames for one token.
        stop = audio.shape[-1] - 2 * self.feature_extractor.hop_length
        if stop <= 0:
            return audio.new_empty((audio.shape[0], 0, self.proj.out_features)), ()
        return torch.cat([self.encode_segment(audio[..., i:i + n]) for i in range(0, stop, n)], dim=1), ()

    def encode_segment(self, audio):
        # keep the frames of the real audio, not of the padding
        mel = self.feature_extractor(audio)[:, :, :math.ceil(audio.shape[-1] / self.feature_extractor.hop_length)]
        batch, n_mels, frames = mel.shape
        window = self.n_window * 2
        full = frames // window
        # windows attend only to themselves: run the full ones as a batch and the shorter tail on its own
        groups = []
        if full > 0:
            groups.append(mel[:, :, :full * window].reshape(batch, n_mels, full, window).movedim(2, 1).flatten(0, 1))
        if frames % window:
            groups.append(mel[:, :, full * window:])

        out = []
        for x in groups:
            x = F.gelu(self.conv1(x))
            x = F.gelu(self.conv2(x)).transpose(1, 2)
            x = x + comfy.ops.cast_to_input(sinusoids(x.shape[1], x.shape[2], x.device), x)
            queue = comfy.model_prefetch.make_prefetch_queue(list(self.layers), x.device, {"prefetch_dynamic_vbars": True})
            for layer in self.layers:
                comfy.model_prefetch.prefetch_queue_pop(queue, x.device, layer, malloc_scope="block")
                x = layer(x)
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None, malloc_scope="block")
            out.append(x.reshape(batch, -1, x.shape[-1]))

        x = torch.cat(out, dim=1)
        x = F.avg_pool1d(x.transpose(1, 2), 2).transpose(1, 2)
        return self.proj(self.ln_post(x))
