import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ldm.minimax.vae as minimax_vae
import comfy.ops
import comfy.quant_ops
from comfy.ldm.minimax.vae import (
    Attention,
    MiniMaxH3ImageVAE,
    MiniMaxH3VideoVAE,
    NonCausalViT3DDecoder,
    PH3ImageVAE,
    ViT3DDecoder,
)
from comfy.ldm.modules.attention import attention_pytorch


class _OffloadedScale:
    """Stands in for a buffer that comfy's dynamic-VRAM offload left on another
    device: it only tracks its device label and can be moved with .to(), like
    the real qk_norm_scale tensor the bug report is about."""

    def __init__(self, device):
        self.device = torch.device(device)

    def to(self, device):
        return _OffloadedScale(device)


class _FakeCK:
    def rms_rope_split_half(self, query, key, freqs, scale, epsilon, rot_dim):
        return self._check(query, key, scale)

    def rms_rope_split_half_(self, query, key, freqs, scale, epsilon, rot_dim):
        return self._check(query, key, scale)

    @staticmethod
    def _check(query, key, scale):
        if scale.device != query.device:
            # mirrors comfy_kitchen's eager backend, which does no device
            # alignment and refuses to run the fused kernel on mixed devices
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but got weight is on "
                f"{scale.device}, different from other tensors on {query.device}"
            )
        return query, key


def test_attention_moves_offloaded_qk_norm_scale_to_input_device(monkeypatch):
    monkeypatch.setattr(comfy.quant_ops, "ck", _FakeCK(), raising=False)

    heads, dim_head = 2, 4
    attn = Attention(heads=heads, dim_head=dim_head)
    # simulate a partially-offloaded VAE: qk_norm_scale sits on a different
    # device than the tensors flowing through the fused rope kernel
    attn._buffers["qk_norm_scale"] = _OffloadedScale("meta")

    batch_size, seq_len = 1, 3
    x = torch.arange(1, 25, dtype=torch.float32).reshape(batch_size, seq_len, heads * dim_head)
    rotary_pos_emb = torch.randn(batch_size, 1, seq_len, dim_head // 2, 2, 2)

    pre_norm = comfy.ops.manual_cast.RMSNorm(heads * dim_head, elementwise_affine=False, eps=1e-5)
    qkv_outputs = []
    hook = attn.to_qkv.register_forward_hook(lambda module, inputs, output: qkv_outputs.append(output))
    with torch.no_grad():
        attn.to_qkv.weight.copy_(torch.eye(heads * dim_head).repeat(3, 1))
        attn.to_qkv.bias.zero_()
        attn.to_out.weight.copy_(torch.eye(heads * dim_head))
        attn.to_out.bias.zero_()
        out = attn.forward(
            x, rotary_pos_emb, pre_norm=pre_norm, residual=None, residual_scale=None
        )
    hook.remove()

    assert out.device == x.device
    normalized = torch.nn.functional.rms_norm(x, (heads * dim_head,), eps=pre_norm.eps)
    expected = torch.nn.functional.linear(normalized, attn.to_qkv.weight, attn.to_qkv.bias)
    unnormalized = torch.nn.functional.linear(x, attn.to_qkv.weight, attn.to_qkv.bias)
    assert len(qkv_outputs) == 1
    torch.testing.assert_close(qkv_outputs[0], expected)
    assert not torch.allclose(qkv_outputs[0], unnormalized)



def test_still_decodes_as_first_latent_of_a_full_clip():
    with torch.device("meta"):
        vae = MiniMaxH3VideoVAE()
    vae.latents_mean, vae.latents_std = torch.zeros(24), torch.ones(24)
    vae.pixel_mean, vae.pixel_std = torch.zeros(1, 3, 1, 1, 1), torch.ones(1, 3, 1, 1, 1)
    seen = []

    def decode_pixels(z):  # every output frame holds its own index / 100
        seen.append(z.shape[2])
        frames = torch.arange(z.shape[2] * vae.vae_ratio_t, dtype=torch.float32) / 100
        return frames.view(1, 1, -1, 1, 1).expand(z.shape[0], 3, -1, z.shape[-2] * vae.vae_ratio, z.shape[-1] * vae.vae_ratio)

    vae._decode_pixels = decode_pixels
    out = vae.decode(torch.zeros(1, 24, 1, 40, 24))  # 640x384, several tiles
    assert out.shape == (1, 3, 1, 640, 384)
    assert set(seen) == {vae.tokens_chunk_size}
    torch.testing.assert_close(out, torch.full_like(out, vae.frame_pre_padding / 100))


def test_vae_layers_use_the_passed_operations():
    # quantized checkpoints load with mixed-precision ops; a layer built from the
    # module-level default keeps its checkpoint dtype and never casts at forward
    for ops in (comfy.ops.manual_cast, comfy.ops.mixed_precision_ops({}, torch.float16)):
        with torch.device("meta"):
            models = (
                PH3ImageVAE(operations=ops, num_layers=1),
                MiniMaxH3ImageVAE(operations=ops, num_layers=1),
                MiniMaxH3VideoVAE(operations=ops, num_layers=1),
                MiniMaxH3VideoVAE(operations=ops, num_layers=1, noncausal_decoder=True),
            )

        for model in models:
            for name, module in model.named_modules():
                if isinstance(module, comfy.ops.CastWeightBiasOp):
                    assert module.comfy_cast_weights or isinstance(module, comfy.ops.MixedPrecisionOp), (
                        f"{type(model).__name__}.{name} ({type(module).__name__}) ignores operations"
                    )
            assert isinstance(model.decoder.x_embedder, ops.Linear)
            assert isinstance(model.decoder.proj_out, ops.Linear)


def _load_bf16_zeros(module):
    sd = {}
    for name, m in module.named_modules():
        prefix = f"{name}." if name else ""
        if isinstance(m, comfy.ops.MixedPrecisionOp):
            sd[f"{prefix}weight"] = torch.zeros(m._orig_shape, dtype=torch.bfloat16)
        for p_name, p in m.named_parameters(recurse=False):
            sd[f"{prefix}{p_name}"] = torch.zeros(p.shape, dtype=torch.bfloat16)
    module.load_state_dict(sd, strict=False, assign=True)


def test_vae_mixed_dtype_forward_casts_weights(monkeypatch):
    monkeypatch.setattr(comfy.quant_ops, "ck", _FakeCK(), raising=False)
    monkeypatch.setattr(minimax_vae, "optimized_attention", attention_pytorch)

    ops = comfy.ops.mixed_precision_ops({}, torch.bfloat16)
    encoder_vae = MiniMaxH3VideoVAE(
        ch=32, ch_mult=(1, 2), num_res_blocks=1, space_down=(2, 1), time_down=(1, 1),
        tiling=False, decoder=False, operations=ops,
    )
    post_quant_conv = ops.Conv3d(4, 4, 1)
    decoder = ViT3DDecoder(
        patch_size=2, patch_size_t=1, in_channels=4, out_channels=3,
        num_layers=1, heads=2, dim_head=8, operations=ops,
    )
    noncausal = NonCausalViT3DDecoder(
        patch_size=2, patch_size_t=1, in_channels=4, out_channels=3,
        num_layers=1, heads=2, dim_head=8, window=2, block=2, time_shift=1,
        frames_to_trim=0, operations=ops,
    )
    for mod in (encoder_vae, post_quant_conv, decoder, noncausal):
        _load_bf16_zeros(mod)

    with torch.no_grad():
        moments = encoder_vae._encode_moments(torch.zeros(1, 3, 2, 8, 8, dtype=torch.float32))
        pixels = decoder(post_quant_conv(torch.zeros(1, 4, 1, 2, 2, dtype=torch.float32)))
        noncausal_chunks = list(noncausal.iter_decode(torch.zeros(1, 4, 1, 2, 2, dtype=torch.float32)))

    assert moments.shape == (1, 48, 2, 4, 4) and moments.dtype == torch.float32 and torch.isfinite(moments).all()
    assert pixels.shape == (1, 3, 1, 4, 4) and pixels.dtype == torch.float32 and torch.isfinite(pixels).all()
    assert len(noncausal_chunks) == 1
    assert noncausal_chunks[0][1].shape == (1, 3, 1, 4, 4) and noncausal_chunks[0][1].dtype == torch.float32
    assert torch.isfinite(noncausal_chunks[0][1]).all()
