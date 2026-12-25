"""Regression tests for RelayVSR chunk_tokens and cache_keyframes configurability."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.conds
import comfy.ldm.wan.model_vsr as model_vsr
import comfy.model_base
from comfy_extras.nodes_wan import RelayVSRConditioning


def test_relay_chunk_size_defaults_and_overrides(monkeypatch):
    # Default constants: chunk = 32768 // 1024 = 32, cache_keyframes = 7.
    assert model_vsr.relay_chunk_size(frames=20, tokens=1024) == 20
    assert model_vsr.relay_chunk_size(frames=39, tokens=1024) == 39
    assert model_vsr.relay_chunk_size(frames=40, tokens=1024) == 32

    # Lowering chunk_tokens and disabling cache_keyframes forces smaller chunks.
    assert model_vsr.relay_chunk_size(frames=8, tokens=1024, chunk_tokens=8192, cache_keyframes=0) == 8
    assert model_vsr.relay_chunk_size(frames=9, tokens=1024, chunk_tokens=8192, cache_keyframes=0) == 8

    # Chunk count never drops below 1 frame even when chunk_tokens < tokens.
    assert model_vsr.relay_chunk_size(frames=5, tokens=1024, chunk_tokens=100, cache_keyframes=0) == 1

    # None falls back to module-level constants (supporting monkey-patched globals).
    monkeypatch.setattr(model_vsr, "RELAY_WAN_CHUNK_TOKENS", 2048)
    monkeypatch.setattr(model_vsr, "RELAY_WAN_CACHE_KEYFRAMES", 0)
    assert model_vsr.relay_chunk_size(frames=5, tokens=1024) == 2


def test_relay_vsr_conditioning_schema_inputs():
    schema = RelayVSRConditioning.define_schema()
    inputs_by_id = {inp.id: inp for inp in schema.inputs}

    chunk_inp = inputs_by_id["chunk_tokens"]
    assert chunk_inp.optional is True
    assert chunk_inp.advanced is True
    assert chunk_inp.default == model_vsr.RELAY_WAN_CHUNK_TOKENS
    assert chunk_inp.min == 1

    cache_inp = inputs_by_id["cache_keyframes"]
    assert cache_inp.optional is True
    assert cache_inp.advanced is True
    assert cache_inp.default == model_vsr.RELAY_WAN_CACHE_KEYFRAMES
    assert cache_inp.min == 0


def test_relay_vsr_conditioning_execute_defaults_and_overrides():
    diffusion_model = SimpleNamespace(
        positive_conditioning=torch.zeros((4, 8)),
        latent_stride=4,
    )
    fake_model = SimpleNamespace(
        model=SimpleNamespace(
            diffusion_model=diffusion_model,
            latent_format=SimpleNamespace(latent_channels=16),
        )
    )
    images = torch.zeros((16, 64, 64, 3))

    # Omitted or equal-to-default values omit override keys to stay compatible
    # with legacy globals monkey-patching.
    out_default = RelayVSRConditioning.execute(fake_model, images)
    cond_default = out_default[0][0][1]
    assert set(cond_default.keys()) == {"lq_images"}
    assert cond_default["lq_images"].shape[0] == 2

    out_explicit_default = RelayVSRConditioning.execute(
        fake_model,
        images,
        chunk_tokens=model_vsr.RELAY_WAN_CHUNK_TOKENS,
        cache_keyframes=model_vsr.RELAY_WAN_CACHE_KEYFRAMES,
    )
    assert set(out_explicit_default[0][0][1].keys()) == {"lq_images"}

    # Custom overrides (including 0 for cache_keyframes) are forwarded.
    out_custom = RelayVSRConditioning.execute(
        fake_model,
        images,
        chunk_tokens=8192,
        cache_keyframes=0,
    )
    cond_custom = out_custom[0][0][1]
    assert cond_custom["chunk_tokens"] == 8192
    assert cond_custom["cache_keyframes"] == 0


def test_wan22_relay_vsr_extra_conds_propagates_chunk_options():
    dummy = comfy.model_base.WAN22_RelayVSR.__new__(comfy.model_base.WAN22_RelayVSR)
    dummy.concat_cond = lambda **kwargs: None
    dummy.encode_adm = lambda **kwargs: None

    lq_images = torch.zeros((2, 32, 32, 3))

    out_plain = dummy.extra_conds(lq_images=lq_images)
    assert "lq_pixels" in out_plain
    assert "chunk_tokens" not in out_plain
    assert "cache_keyframes" not in out_plain

    out_custom = dummy.extra_conds(lq_images=lq_images, chunk_tokens=8192, cache_keyframes=0)
    assert isinstance(out_custom["chunk_tokens"], comfy.conds.CONDConstant)
    assert out_custom["chunk_tokens"].cond == 8192
    assert isinstance(out_custom["cache_keyframes"], comfy.conds.CONDConstant)
    assert out_custom["cache_keyframes"].cond == 0


class _RecordingBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, hidden, e0, chunk_freqs, context, cache, start, store, transformer_options=None):
        opts = transformer_options or {}
        self.calls.append((start, store, opts.get("grid_sizes"), cache is not None))
        return hidden


def _make_stub_relay_model(block):
    model = nn.Module.__new__(model_vsr.RelayVSRWanModel)
    nn.Module.__init__(model)
    model.patch_size = (1, 2, 2)
    model.freq_dim = 16
    model.dim = 16
    model.num_heads = 2
    model.out_dim = 4
    model.time_embedding = lambda t: torch.zeros((t.shape[0], 16))
    model.time_projection = lambda e: torch.zeros((e.shape[0], 1, 6 * 16))
    model.text_embedding = lambda c: c
    model.lq_proj_in = lambda v: torch.zeros((v.shape[0], v.shape[2] * 4, 16))
    model.patch_embedding = lambda p: torch.zeros((p.shape[0], 16, p.shape[2], 2, 2))
    model.head = lambda h, e: h
    model.unpatchify = lambda h, grid: torch.zeros((1, 4, grid[0], 4, 4))
    model.blocks = nn.ModuleList([block])
    return model


@pytest.mark.parametrize(
    ("chunk_tokens", "cache_keyframes", "expected_calls"),
    [
        (None, None, [(0, False, (9, 2, 2), False)]),
        (
            16,
            0,
            [
                (0, True, (4, 2, 2), True),
                (4, True, (4, 2, 2), True),
                (8, False, (1, 2, 2), True),
            ],
        ),
    ],
)
def test_relay_vsr_forward_orig_chunking(chunk_tokens, cache_keyframes, expected_calls):
    block = _RecordingBlock()
    model = _make_stub_relay_model(block)

    frames, height, width = 9, 4, 4
    tokens = (height // 2) * (width // 2)  # 4 tokens per frame
    x = torch.zeros((1, 4, frames, height, width))
    t = torch.tensor([1.0])
    context = torch.zeros((1, 2, 16))
    freqs = torch.zeros((1, frames * tokens, 8))
    lq_pixels = torch.zeros((1, 3, frames, 16, 16))

    out = model_vsr.RelayVSRWanModel.forward_orig(
        model,
        x,
        t,
        context,
        freqs=freqs,
        lq_pixels=lq_pixels,
        transformer_options={},
        chunk_tokens=chunk_tokens,
        cache_keyframes=cache_keyframes,
    )
    assert out.shape == (1, 4, frames, height, width)
    assert block.calls == expected_calls
