"""Unit tests for VOVR-Fast model detection, DiT chunking/tiling, codecs, and DINOv2 base loading."""
import json
import pytest
import torch

import comfy.clip_vision
import comfy.latent_formats
import comfy.model_detection
import comfy.model_management
import comfy.ops
import comfy.sd
import comfy.supported_models
from comfy.ldm.wan.model_vovr import VOVRGrid, VOVRWanModel, vovr_chunk_ranges, vovr_nlatent
from comfy.ldm.wan.vae_vovr import FutureCacheWanVAE, LRCondDecoder, TAEBi


def _dummy_vovr_state_dict(with_lora: bool = False, packed_img_emb: bool = False):
    dim, ffn, out_dim, in_dim, dino_dim = 1536, 8960, 16, 32, 768
    sd = {
        "head.modulation": torch.zeros(1, 2, dim),
        "head.head.weight": torch.zeros(out_dim * 4, dim),
        "patch_embedding.weight": torch.zeros(dim, in_dim, 1, 2, 2),
        "blocks.0.ffn.0.weight": torch.zeros(ffn, dim),
        "blocks.1.ffn.0.weight": torch.zeros(ffn, dim),
        "img_emb.proj.0.weight": torch.ones(dino_dim),
        "img_emb.proj.0.bias": torch.zeros(dino_dim),
        "img_emb.proj.1.weight": torch.zeros(dino_dim, dino_dim // 2 if packed_img_emb else dino_dim),
        "img_emb.proj.3.weight": torch.zeros(dim, dino_dim),
    }
    if with_lora:
        sd["blocks.0.ffn.0.lora_down.weight"] = torch.full((4, dim), 0.5)
        sd["blocks.0.ffn.0.lora_up.weight"] = torch.full((ffn, 4), 0.25)
    return sd


def test_vovr_model_detection_and_lora_folding():
    sd = _dummy_vovr_state_dict(with_lora=True, packed_img_emb=True)
    cfg = comfy.model_detection.detect_unet_config(sd, "")
    assert cfg is not None
    assert cfg["image_model"] == "wan2.1"
    assert cfg["model_type"] == "vovr"
    assert cfg["in_dim"] == 32
    assert cfg["out_dim"] == 16
    assert cfg["dino_dim"] == 768
    assert cfg["num_layers"] == 2

    mc = comfy.model_detection.model_config_from_unet_config(cfg)
    assert isinstance(mc, comfy.supported_models.WAN21_VOVR)
    assert mc.sampling_settings["multiplier"] == 1.0
    assert mc.sampling_settings["shift"] == 1.0

    folded = mc.process_unet_state_dict(dict(sd))
    assert "blocks.0.ffn.0.lora_down.weight" not in folded
    assert "blocks.0.ffn.0.lora_up.weight" not in folded
    assert torch.allclose(folded["blocks.0.ffn.0.weight"], torch.full((8960, 1536), 0.5))


def test_vovr_lora_folding_rejects_incomplete_and_dequantizes_scaled():
    mc = comfy.supported_models.WAN21_VOVR({"image_model": "wan2.1", "model_type": "vovr"})

    incomplete = _dummy_vovr_state_dict(with_lora=True)
    incomplete.pop("blocks.0.ffn.0.lora_up.weight")
    with pytest.raises(ValueError, match="Incomplete VOVR embedded LoRA"):
        mc.process_unet_state_dict(incomplete)

    scaled_sd = {
        "blocks.0.self_attn.q.weight": torch.full((16, 16), 2.0, dtype=torch.float8_e4m3fn),
        "blocks.0.self_attn.q.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "blocks.0.self_attn.q.comfy_quant": torch.tensor(
            list(json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")), dtype=torch.uint8
        ),
        "blocks.0.self_attn.q.lora_down.weight": torch.full((2, 16), 0.5),
        "blocks.0.self_attn.q.lora_up.weight": torch.full((16, 2), 0.25),
    }
    merged = mc.process_unet_state_dict(scaled_sd)
    assert "blocks.0.self_attn.q.comfy_quant" not in merged
    assert "blocks.0.self_attn.q.weight_scale" not in merged
    # dequant base = 2.0 * 0.5 = 1.0; lora delta = 2 * 0.5 * 0.25 = 0.25 -> 1.25
    assert torch.allclose(merged["blocks.0.self_attn.q.weight"].float(), torch.full((16, 16), 1.25), atol=1e-2)

    missing_fp8_scale = {
        "blocks.0.self_attn.q.weight": torch.full((16, 16), 2.0, dtype=torch.float8_e4m3fn),
        "blocks.0.self_attn.q.comfy_quant": torch.tensor(
            list(json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")), dtype=torch.uint8
        ),
        "blocks.0.self_attn.q.lora_down.weight": torch.full((2, 16), 0.5),
        "blocks.0.self_attn.q.lora_up.weight": torch.full((16, 2), 0.25),
    }
    with pytest.raises(ValueError, match="Missing float8_e4m3fn weight_scale"):
        mc.process_unet_state_dict(missing_fp8_scale)


def test_vovr_latent_format_roundtrip():
    fmt = comfy.latent_formats.VOVR()
    x = torch.randn(1, 16, 3, 8, 8)
    y = fmt.process_out(fmt.process_in(x))
    assert torch.allclose(x, y, atol=1e-5)


def test_vovr_chunk_ranges_and_grid():
    assert vovr_nlatent(1) == 1
    assert vovr_nlatent(5) == 2
    assert vovr_nlatent(6) == 3
    assert vovr_nlatent(17) == 5
    assert vovr_chunk_ranges(5, (2, 2, 2)) == [(0, 2, 0), (2, 4, 0), (4, 5, 2)]

    grid = VOVRGrid((5, 300, 400), tile=256, overlap=64)
    assert (grid.h, grid.w) == (304, 400)
    assert len(grid.coords) == 4
    w_sum = torch.zeros((grid.h // 8, grid.w // 8))
    for ij in grid.coords:
        ys, xs = grid.region(ij, 8)
        w_sum[ys, xs] += grid.weight(ij, 8)
    assert (w_sum > 0).all()


def test_vovr_wan_model_forward_single_and_tiled():
    torch.manual_seed(0)
    model = VOVRWanModel(
        in_dim=8,
        out_dim=4,
        dim=64,
        ffn_dim=128,
        freq_dim=32,
        num_heads=2,
        num_layers=1,
        dino_dim=32,
        operations=comfy.ops.disable_weight_init,
    ).eval()
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.02)

    x = torch.randn(1, 4, 2, 32, 32)
    lq = torch.randn(1, 4, 2, 32, 32)
    t = torch.ones(1)
    grid = VOVRGrid((5, 256, 256), tile=128, overlap=32)
    dino = torch.randn(1, len(grid.coords), len(grid.chunks), 16, 32)
    with torch.inference_mode():
        out = model._forward(
            x, t, context=None,
            vovr_lq_latent=lq,
            vovr_dino=dino,
            vovr_grid=((5, 256, 256), 128, 32),
        )
    assert out.shape == x.shape
    assert torch.isfinite(out).all()


def test_vovr_tae_bi_and_lrdec_streaming_and_tiling():
    torch.manual_seed(0)
    tae = TAEBi(latent_channels=16, enc_lookahead="stage2", dec_lookahead="stage2", super_decoder=True).eval()
    for p in tae.parameters():
        torch.nn.init.normal_(p, std=0.01)
    tae.latent_mean.zero_()
    tae.latent_std.fill_(1.0)

    # 6-frame clip: vovr_nlatent(6) == 3 for both untiled and tiled encode
    video = torch.randn(1, 3, 6, 36, 36).clamp(-1, 1)
    with torch.inference_mode():
        lat = tae.encode(video)
        assert lat.shape == (1, 16, 3, 6, 6)
        lat_tiled = tae.encode_tiled(video, tile_x=128, tile_y=128, overlap=16)
        assert lat_tiled.shape == lat.shape
        assert torch.allclose(lat, lat_tiled, atol=1e-4)

        ref = torch.rand(6, 36, 36, 3)
        out_buf = torch.empty(tae.decode_output_shape(lat.shape, reference=ref))
        rec = tae.decode(lat, reference=ref, output_buffer=out_buf)
        assert rec is out_buf
        assert rec.shape == (1, 3, 6, 36, 36)

        odd_lat = torch.randn(1, 16, 2, 5, 5)
        odd_rec = tae.decode_tiled(odd_lat, tile_x=16, tile_y=16, overlap=4)
        assert odd_rec.shape == (1, 3, 5, 40, 40)

    lrdec = LRCondDecoder(dec_lookahead="stage2").eval()
    for p in lrdec.parameters():
        torch.nn.init.normal_(p, std=0.01)
    lrdec.latent_mean.zero_()
    lrdec.latent_std.fill_(1.0)
    with torch.inference_mode():
        out = lrdec.decode_tiled(lat, tile_x=16, tile_y=16, overlap=4, reference=ref)
        assert out.shape == (1, 3, 6, 36, 36)
        assert out.min() >= 0.0 and out.max() <= 1.0


def test_vovr_fcvae_streaming_and_tiling():
    torch.manual_seed(0)
    vae = FutureCacheWanVAE(base_dim=8, z_dim=4, dim_mult=(1, 1, 2, 2), num_res_blocks=1).eval()
    for p in vae.parameters():
        torch.nn.init.normal_(p, std=0.01)
    video = torch.randn(1, 3, 6, 36, 36).clamp(-1, 1)
    with torch.inference_mode():
        lat = vae.encode(video)
        assert lat.shape == (1, 4, 3, 6, 6)
        lat_tiled = vae.encode_tiled(video, tile_x=128, tile_y=128, overlap=16)
        assert lat_tiled.shape == lat.shape
        assert torch.allclose(lat, lat_tiled, atol=1e-4)

        ref = torch.rand(6, 36, 36, 3)
        rec = vae.decode_tiled(lat, tile_x=16, tile_y=16, overlap=4, reference=ref)
        assert rec.shape == (1, 3, 6, 36, 36)

        too_long_ref = torch.rand(12, 36, 36, 3)
        with pytest.raises(ValueError, match="FC-VAE decode emitted"):
            vae.decode(lat, reference=too_long_ref, tile_size=128, tile_overlap=16)


def test_vovr_vae_oom_fallback_forwards_reference():
    torch.manual_seed(0)
    tae = TAEBi(latent_channels=16, enc_lookahead="stage2", dec_lookahead="stage2", super_decoder=True).eval()
    for p in tae.parameters():
        torch.nn.init.normal_(p, std=0.01)
    tae.latent_mean.zero_()
    tae.latent_std.fill_(1.0)
    vae = comfy.sd.VAE(sd=tae.state_dict(), device=torch.device("cpu"), dtype=torch.float32)

    orig_decode = vae.first_stage_model.decode
    seen_tiled = {}

    def oom_once(*args, **kwargs):
        raise comfy.model_management.OOM_EXCEPTION("simulated OOM")

    orig_decode_tiled = vae.first_stage_model.decode_tiled

    def spy_decode_tiled(latent, **kwargs):
        seen_tiled.update(kwargs)
        vae.first_stage_model.decode = orig_decode
        return orig_decode_tiled(latent, **kwargs)

    vae.first_stage_model.decode = oom_once
    vae.first_stage_model.decode_tiled = spy_decode_tiled

    lat = torch.randn(1, 16, 3, 6, 6)
    ref = torch.rand(6, 36, 36, 3)
    with torch.inference_mode():
        out = vae.decode(lat, vae_options={"reference": ref, "tile_size": 128, "tile_overlap": 16})
    assert seen_tiled.get("reference") is ref
    assert out.shape == (1, 6, 36, 36, 3)


def test_encode_tiled_owned_preserves_legacy_chunked_vae_signature():
    class _LegacyChunkedVAE(torch.nn.Module):
        comfy_has_chunked_io = True

        def encode_tiled(self, x, tile_x=None, tile_y=None, overlap=None, tile_t=None, overlap_t=None):
            return x

    vae = comfy.sd.VAE.__new__(comfy.sd.VAE)
    vae.first_stage_model = _LegacyChunkedVAE()
    vae.process_input = lambda x: x
    vae.vae_dtype = torch.float32
    vae.device = torch.device("cpu")
    vae.output_device = torch.device("cpu")
    vae.vae_output_dtype = lambda: torch.float32
    samples = torch.zeros(1, 3, 2, 16, 16)
    out = vae._encode_tiled_owned(samples, tile_x=64, tile_y=64, overlap=8)
    assert out.shape == samples.shape


def test_meta_dinov2_key_conversion():
    sd = {
        "cls_token": torch.zeros(1, 1, 768),
        "pos_embed": torch.zeros(1, 1370, 768),
        "mask_token": torch.zeros(1, 768),
        "patch_embed.proj.weight": torch.zeros(768, 3, 14, 14),
        "patch_embed.proj.bias": torch.zeros(768),
        "norm.weight": torch.ones(768),
        "norm.bias": torch.zeros(768),
    }
    for i in range(12):
        bp = f"blocks.{i}"
        sd[f"{bp}.norm1.weight"] = torch.ones(768)
        sd[f"{bp}.norm1.bias"] = torch.zeros(768)
        sd[f"{bp}.norm2.weight"] = torch.ones(768)
        sd[f"{bp}.norm2.bias"] = torch.zeros(768)
        sd[f"{bp}.ls1.gamma"] = torch.ones(768)
        sd[f"{bp}.ls2.gamma"] = torch.ones(768)
        sd[f"{bp}.attn.qkv.weight"] = torch.zeros(768 * 3, 768)
        sd[f"{bp}.attn.qkv.bias"] = torch.zeros(768 * 3)
        sd[f"{bp}.attn.proj.weight"] = torch.zeros(768, 768)
        sd[f"{bp}.attn.proj.bias"] = torch.zeros(768)
        sd[f"{bp}.mlp.fc1.weight"] = torch.zeros(3072, 768)
        sd[f"{bp}.mlp.fc1.bias"] = torch.zeros(3072)
        sd[f"{bp}.mlp.fc2.weight"] = torch.zeros(768, 3072)
        sd[f"{bp}.mlp.fc2.bias"] = torch.zeros(768)
    conv = comfy.clip_vision._convert_meta_dinov2(sd)
    assert "encoder.layer.11.layer_scale2.lambda1" in conv
    assert conv["embeddings.mask_token"].shape == (1, 768)
    assert conv["encoder.layer.0.attention.attention.query.weight"].shape == (768, 768)
