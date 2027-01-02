"""Unit tests for the Muse-Glimmer vision encoder and image preprocessing."""
import torch
import torch.nn.functional as F

from comfy.cli_args import args

args.cpu = True

import comfy.ops  # noqa: E402
from comfy.text_encoders import muse_glimmer as muse  # noqa: E402
from comfy.text_encoders import qwen_vl  # noqa: E402


def _tiny_vision_cfg():
    return muse.MuseGlimmerVisionConfig(
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=5,
        num_attention_heads=4,
        patch_size=2,
        patch_temporal=2,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        out_hidden_size=256,
        projector_hidden_size=80,
        text_hidden_size=48,
    )


def _reference_vision_forward(sd, cfg, pix, gh, gw):
    """Independent pure-torch transcription of HF MuseGlimmerModel.get_image_features."""
    D, H, L, side = cfg.hidden_size, cfg.num_attention_heads, cfg.num_hidden_layers, cfg.pos_emb_height
    hd = D // H
    n = gh * gw
    x = pix @ sd["patch_embedder.patch_embedding.weight"].T
    q = torch.arange(n, dtype=torch.float32)
    row, col = q // gh, q % gh
    y = (row + 0.5) * 2.0 / gw - 1.0
    xg = (col + 0.5) * 2.0 / gh - 1.0
    table = sd["patch_embedder.position_embedding_table.weight"].T.reshape(1, D, side, side)
    pos = F.grid_sample(
        table, torch.stack((xg, y), -1).view(1, 1, n, 2), mode="bilinear", align_corners=False, padding_mode="zeros"
    ).view(D, n).T
    x = x + pos
    x = F.layer_norm(x, (D,), sd["ln_pre.weight"], sd["ln_pre.bias"], 1e-5)

    order, cu_list = qwen_vl.vision_window_index(torch.tensor([[1, gh, gw]]), side * cfg.patch_size, 1, cfg.patch_size)
    cu_win = torch.unique_consecutive(torch.tensor(cu_list, dtype=torch.int32))
    x = x[order]

    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd // 2, 2, dtype=torch.float32) / (hd // 2)))
    hh, ww = torch.meshgrid(torch.arange(gh), torch.arange(gw), indexing="ij")
    pos_wh = torch.stack((ww.flatten() + 1, hh.flatten() + 1), -1)[order].float()
    freqs = (pos_wh[..., None] * inv).flatten(1)
    emb = torch.cat((freqs, freqs), -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]

    def rot(t):
        a, b = t.chunk(2, -1)
        return torch.cat((-b, a), -1)

    cu_full = torch.tensor([0, n], dtype=torch.int32)
    for i in range(L):
        p = f"layers.{i}."
        cu = cu_full if cfg.layer_types[i] == "full_attention" else cu_win
        h = F.layer_norm(x, (D,), sd[p + "norm1.weight"], sd[p + "norm1.bias"], 1e-5)
        qq = F.linear(h, sd[p + "attn.q_proj.weight"], sd[p + "attn.q_proj.bias"]).view(n, H, hd)
        kk = F.linear(h, sd[p + "attn.k_proj.weight"], sd[p + "attn.k_proj.bias"]).view(n, H, hd)
        vv = F.linear(h, sd[p + "attn.v_proj.weight"], sd[p + "attn.v_proj.bias"]).view(n, H, hd)
        qq = qq * cos + rot(qq) * sin
        kk = kk * cos + rot(kk) * sin
        outs = [
            F.scaled_dot_product_attention(qq[s:e].transpose(0, 1), kk[s:e].transpose(0, 1), vv[s:e].transpose(0, 1)).transpose(0, 1)
            for s, e in zip(cu[:-1].tolist(), cu[1:].tolist())
        ]
        x = x + F.linear(torch.cat(outs, 0).reshape(n, D), sd[p + "attn.proj.weight"], sd[p + "attn.proj.bias"])
        h = F.layer_norm(x, (D,), sd[p + "norm2.weight"], sd[p + "norm2.bias"], 1e-5)
        x = x + F.linear(F.gelu(F.linear(h, sd[p + "mlp.fc1.weight"], sd[p + "mlp.fc1.bias"])), sd[p + "mlp.fc2.weight"], sd[p + "mlp.fc2.bias"])

    x = x[torch.argsort(order)]
    x = F.layer_norm(x, (D,), sd["ln_post.weight"], sd["ln_post.bias"], 1e-5)
    x = x.view(gh // 2, 2, gw // 2, 2, D).permute(0, 2, 4, 1, 3).reshape(-1, D * 4)
    x = F.gelu(F.linear(F.gelu(F.linear(x, sd["adapter.fc1.weight"])), sd["adapter.fc2.weight"]))
    x = F.linear(x, sd["projection.weight"])
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)


def test_smart_resize_golden_grids():
    expected = {
        (480, 640): (476, 644),
        (1024, 1024): (1036, 1036),
        (3000, 2000): (2184, 1456),
        (50, 37): (28, 28),
        (2160, 3840): (1344, 2380),
    }
    for (h, w), target in expected.items():
        th, tw = muse.smart_resize_muse_glimmer(h, w, 28, 4096)
        assert (th, tw) == target
        assert (th // 28) * (tw // 28) <= 4096


def test_process_image_patchify_layout():
    # Exact 28x56 image (no resize) verifies raster order and frame duplication (T, C, p, p).
    img = torch.arange(28 * 56 * 3, dtype=torch.float32).view(1, 28, 56, 3) / (28 * 56 * 3)
    patches, grid = muse.process_muse_glimmer_image(img, patch_size=14, merge_size=2, patch_temporal=2, max_tokens=4096)
    assert grid.tolist() == [[1, 2, 4]]
    assert patches.shape == (8, 1176)
    # Temporal duplication: second half of every patch vector equals first half.
    torch.testing.assert_close(patches[:, :588], patches[:, 588:])


def test_vision_encoder_matches_pure_torch_reference():
    torch.manual_seed(0)
    cfg = _tiny_vision_cfg()
    vis = muse.MuseGlimmerVision(cfg, device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init).eval()
    for p in vis.parameters():
        torch.nn.init.normal_(p, std=0.2)
    sd = vis.state_dict()
    for gh, gw in ((6, 10), (12, 10), (4, 4), (10, 6), (14, 18)):
        pix = torch.randn(gh * gw, 2 * 3 * cfg.patch_size * cfg.patch_size)
        with torch.inference_mode():
            out = vis(pix, torch.tensor([[1, gh, gw]]))
            ref = _reference_vision_forward(sd, cfg, pix, gh, gw)
        assert out.shape == ((gh // 2) * (gw // 2), cfg.text_hidden_size)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_vision_encoder_bfloat16_forward():
    torch.manual_seed(0)
    cfg = _tiny_vision_cfg()
    vis_bf16 = muse.MuseGlimmerVision(cfg, device="cpu", dtype=torch.bfloat16, operations=comfy.ops.disable_weight_init).eval()
    for p in vis_bf16.parameters():
        torch.nn.init.normal_(p, std=0.2)
    sd_fp32 = {k: v.float() for k, v in vis_bf16.state_dict().items()}
    for gh, gw in ((4, 4), (6, 10), (10, 6)):
        pix = torch.randn(gh * gw, 2 * 3 * cfg.patch_size * cfg.patch_size, dtype=torch.bfloat16)
        grid = torch.tensor([[1, gh, gw]])
        with torch.inference_mode():
            pe_out = vis_bf16.patch_embedder(pix, grid)
            out = vis_bf16(pix, grid)
            ref = _reference_vision_forward(sd_fp32, cfg, pix.float(), gh, gw)
        assert pe_out.dtype == torch.bfloat16 and pe_out.shape == (gh * gw, cfg.hidden_size)
        assert out.dtype == torch.bfloat16 and out.shape == ((gh // 2) * (gw // 2), cfg.text_hidden_size)
        assert torch.isfinite(out).all()
        cos = F.cosine_similarity(out.float(), ref, dim=-1).min().item()
        assert cos > 0.999, f"bf16 cos={cos} for grid ({gh}, {gw})"


def test_interpolated_pos_embed_matches_bilinear_taps():
    torch.manual_seed(0)
    cfg = _tiny_vision_cfg()
    side = cfg.pos_emb_height
    try:
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights
    except ImportError:
        get_vision_interpolation_indices_and_weights = None

    grids = [
        torch.tensor([[1, 4, 4]]),                    # square, identity
        torch.tensor([[1, 6, 4]]),                    # non-square portrait
        torch.tensor([[1, 4, 6]]),                    # non-square landscape
        torch.tensor([[1, 8, 6]]),                    # upsampling (grid > pos_emb)
        torch.tensor([[1, 6, 10]]),                   # upsampling non-square
        torch.tensor([[1, 1, 1]]),                    # single-patch boundary
        torch.tensor([[1, 1, 5]]),                    # 1xN edge taps
        torch.tensor([[1, 5, 1]]),                    # Nx1 edge taps
        torch.tensor([[1, 1, 1], [1, 6, 4], [2, 8, 6]]),  # ragged multi-image + temporal
    ]

    for dtype in (torch.float32, torch.bfloat16):
        pe = muse.MuseGlimmerVisionPatchEmbedder(cfg, device="cpu", dtype=dtype, operations=comfy.ops.disable_weight_init).eval()
        with torch.no_grad():
            pe.position_embedding_table.weight.normal_(std=0.5)
        table_f = pe.position_embedding_table.weight.detach().T.reshape(1, cfg.hidden_size, side, side).float()
        for grid in grids:
            with torch.inference_mode():
                actual = pe._interpolated_pos_embed(grid, torch.device("cpu"), dtype)
            assert actual.dtype == dtype
            # Compare against F.grid_sample reference in FP32.
            parts = []
            for gt, gh, gw in grid.tolist():
                n = gh * gw
                q = torch.arange(n, dtype=torch.float32)
                row = torch.floor_divide(q, gh)
                col = q - row * gh
                xg = (col + 0.5) * (2.0 / gh) - 1.0
                yg = (row + 0.5) * (2.0 / gw) - 1.0
                sample_grid = torch.stack((xg, yg), dim=-1).view(1, 1, n, 2)
                pos = F.grid_sample(table_f, sample_grid, mode="bilinear", align_corners=False, padding_mode="zeros")
                pos = pos.view(cfg.hidden_size, n).T
                if gt > 1:
                    pos = pos.repeat(gt, 1)
                parts.append(pos)
            gs_ref = torch.cat(parts, dim=0)
            if dtype == torch.float32:
                torch.testing.assert_close(actual, gs_ref, rtol=1e-5, atol=1e-5)
            else:
                torch.testing.assert_close(actual.float(), gs_ref, rtol=1e-2, atol=1e-2)
            # When transformers is installed, require bit-exact parity with HF's tap gather in both FP32 and BF16.
            if get_vision_interpolation_indices_and_weights is not None:
                hf_idx, hf_w = get_vision_interpolation_indices_and_weights(
                    grid[:, [0, 2, 1]],
                    num_grid_per_side=side,
                    mode="bilinear",
                    align_corners=False,
                    spatial_merge_size=1,
                    padding="zeros",
                )
                with torch.inference_mode():
                    hf_pos = (pe.position_embedding_table(hf_idx) * hf_w[:, :, None]).sum(dim=1).to(dtype=dtype)
                assert torch.equal(actual, hf_pos), f"mismatch vs HF taps for dtype={dtype}, grid={grid.tolist()}"


def test_vision_encoder_matches_hf_transformers_if_installed():
    import pytest
    hf_cfg_mod = pytest.importorskip("transformers.models.muse_glimmer.configuration_muse_glimmer")
    hf_mod = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")
    hf_proc_mod = pytest.importorskip("transformers.models.muse_glimmer.image_processing_muse_glimmer")

    torch.manual_seed(0)
    cfg = _tiny_vision_cfg()
    hf_vc = hf_cfg_mod.MuseGlimmerVisionConfig(
        hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size,
        num_attention_heads=cfg.num_attention_heads, num_hidden_layers=cfg.num_hidden_layers,
        pos_emb_height=cfg.pos_emb_height, pos_emb_width=cfg.pos_emb_width, patch_size=cfg.patch_size,
    )
    hf_full = hf_cfg_mod.MuseGlimmerConfig(
        vision_config=hf_vc.to_dict(),
        text_config=dict(hidden_size=cfg.text_hidden_size, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=24, vocab_size=300),
        out_hidden_size=cfg.out_hidden_size, projector_hidden_size=cfg.projector_hidden_size,
    )
    hf_model = hf_mod.MuseGlimmerModel(hf_full).eval()
    for p in hf_model.parameters():
        torch.nn.init.normal_(p, std=0.2)

    vis = muse.MuseGlimmerVision(cfg, device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init).eval()
    mapped = {}
    for k, v in hf_model.state_dict().items():
        if k.startswith("vision_tower."):
            mapped[k[len("vision_tower."):]] = v
        elif k.startswith("vision_adapter."):
            mapped["adapter." + k[len("vision_adapter."):]] = v
        elif k.startswith("vision_projection."):
            mapped["projection." + k[len("vision_projection."):]] = v
    missing, unexpected = vis.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected

    for gh, gw in ((6, 10), (12, 10), (4, 4), (10, 6), (14, 18)):
        pix = torch.randn(gh * gw, 2 * 3 * cfg.patch_size * cfg.patch_size)
        grid = torch.tensor([[1, gh, gw]])
        with torch.inference_mode():
            ref = hf_model.get_image_features(pix, grid).pooler_output[0]
            out = vis(pix, grid)
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)

    # Also verify image preprocessing parity against MuseGlimmerImageProcessor.
    import numpy as np
    from PIL import Image
    proc = hf_proc_mod.MuseGlimmerImageProcessor(image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=1, max_image_tokens=4096)
    rng = np.random.default_rng(0)
    for h, w in ((480, 640), (50, 37), (1024, 1024)):
        arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        ref_pv = proc(images=[Image.fromarray(arr)], return_tensors="pt")["pixel_values"]
        comfy_img = torch.from_numpy(arr).float().unsqueeze(0) / 255.0
        out_pv, out_grid = muse.process_muse_glimmer_image(comfy_img)
        assert out_pv.shape == ref_pv.shape
        torch.testing.assert_close(out_pv, ref_pv, rtol=1e-5, atol=1e-5)


def test_normalize_and_load_vision_weights():
    import dataclasses
    import json
    from tokenizers import Tokenizer, models
    import comfy.sd

    # Build a tiny Muse + Vision state dict using raw HF prefixes.
    vcfg = _tiny_vision_cfg()
    tcfg = {
        "vocab_size": 300,
        "hidden_size": vcfg.text_hidden_size,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 24,
        "sliding_window": 16,
        "pad_token_id": 0,
        "stop_tokens": [1],
        "vision": dataclasses.asdict(vcfg),
    }
    full = muse.MuseGlimmer(tcfg, dtype=torch.bfloat16, device="cpu", operations=comfy.ops.disable_weight_init)
    with torch.no_grad():
        for p in full.parameters():
            torch.nn.init.normal_(p, std=0.2)
    assert full.visual is not None
    # Verify text-only checkpoint leaves visual as None
    tcfg_no_vis = {k: v for k, v in tcfg.items() if k != "vision"}
    text_only = muse.MuseGlimmer(tcfg_no_vis, dtype=torch.bfloat16, device="cpu", operations=comfy.ops.disable_weight_init)
    assert text_only.visual is None

    # Map keys to raw HF prefixes and verify normalize_state_dict + load_text_encoder_state_dicts.
    raw_sd = {}
    for k, v in full.state_dict().items():
        if k.startswith("model."):
            raw_sd["model.language_model." + k[len("model."):]] = v.clone()
        elif k.startswith("visual.adapter."):
            raw_sd["model.vision_adapter." + k[len("visual.adapter."):]] = v.clone()
        elif k.startswith("visual.projection."):
            raw_sd["model.vision_projection." + k[len("visual.projection."):]] = v.clone()
        elif k.startswith("visual."):
            raw_sd["model.vision_tower." + k[len("visual."):]] = v.clone()
        else:
            raw_sd[k] = v.clone()

    assert muse.is_muse_state_dict(raw_sd)
    norm = muse.normalize_state_dict(raw_sd)
    assert "visual.patch_embedder.patch_embedding.weight" in norm
    assert "visual.adapter.fc1.weight" in norm
    assert "visual.projection.weight" in norm
    # Verify auto-inference of vision config when muse_glimmer_config is absent.
    inferred = muse.checkpoint_config(dict(norm))
    assert inferred is not None and "vision" in inferred
    assert inferred["vision"]["num_hidden_layers"] == vcfg.num_hidden_layers
    assert inferred["vision"]["hidden_size"] == vcfg.hidden_size
    assert inferred["vision"]["pos_emb_height"] == vcfg.pos_emb_height

    # Full load_text_encoder_state_dicts with embedded config + tokenizer_json.
    vocab = {"<|pad|>": 0, "<|eot|>": 1, "<|image_start|>": 2, "<|image_end|>": 3, "<|patch|>": 4, "hello": 5}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    raw_sd["tokenizer_json"] = torch.tensor(list(tok.to_str().encode("utf-8")), dtype=torch.uint8)
    raw_sd["muse_glimmer_config"] = torch.tensor(list(json.dumps(tcfg).encode("utf-8")), dtype=torch.uint8)
    clip = comfy.sd.load_text_encoder_state_dicts([raw_sd], disable_dynamic=True)
    loaded = clip.cond_stage_model.muse_glimmer.transformer
    assert loaded.visual is not None
    torch.testing.assert_close(
        loaded.visual.projection.weight.detach().float(),
        full.visual.projection.weight.detach().float(),
    )


def test_vision_dynamic_vram_priority_and_module_invariance():
    import dataclasses

    vcfg = _tiny_vision_cfg()
    tcfg = {
        "vocab_size": 300,
        "hidden_size": vcfg.text_hidden_size,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 24,
        "sliding_window": 16,
        "vision": dataclasses.asdict(vcfg),
    }
    m = muse.MuseGlimmer(tcfg, dtype=torch.bfloat16, device="cpu", operations=comfy.ops.disable_weight_init)
    v = m.visual
    assert v is not None

    for mode in (False, True):
        m.generation_mode = mode
        mods = m.get_dynamic_vram__modules()
        assert mods == [m.model, v]
        units, last = m.get_dynamic_vram__units()
        assert last == [m.model.embed_tokens, [v.patch_embedder, v.ln_pre], *v.layers, [v.ln_post, v.adapter, v.projection]]
        # Every parameterized vision submodule must sit in last units (lowest VBAR priority), never in primary units.
        primary_mods = {mod for unit in units for root in (unit if isinstance(unit, (list, tuple)) else [unit]) for mod in root.modules()}
        last_mods = {mod for unit in last for root in (unit if isinstance(unit, (list, tuple)) else [unit]) for mod in root.modules()}
        for sub in v.modules():
            if sub in (v, v.layers):
                continue
            assert sub not in primary_mods
            assert sub in last_mods


def test_preprocess_embed_splice_and_generate_with_image():
    import dataclasses

    torch.manual_seed(0)
    vcfg = _tiny_vision_cfg()
    tcfg = {
        "vocab_size": 300,
        "hidden_size": vcfg.text_hidden_size,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 24,
        "sliding_window": 16,
        "pad_token_id": 0,
        "stop_tokens": [1],
        "vision": dataclasses.asdict(vcfg),
    }
    clip_model = muse.MuseGlimmerClipModel(device="cpu", dtype=torch.float32, model_options={"muse_glimmer_config": tcfg})
    with torch.no_grad():
        for p in clip_model.parameters():
            torch.nn.init.normal_(p, std=0.1)
    clip_model.eval()

    # 8x12 image with patch_size=2, merge_size=2 -> factor=4 -> grid 4x6 -> 6 merged image tokens.
    img = torch.rand(1, 8, 12, 3)
    row = [2, {"type": "image", "data": img}, 3, 5, 6]
    with torch.inference_mode():
        embeds, mask, num_toks, embeds_info = clip_model.process_tokens([row], torch.device("cpu"))
        assert len(embeds_info) == 1
        assert embeds_info[0]["type"] == "image"
        assert embeds_info[0]["index"] == 1
        assert embeds_info[0]["size"] == 6
        assert embeds_info[0]["extra"].tolist() == [[1, 4, 6]]
        assert embeds.shape == (1, 1 + 6 + 3, vcfg.text_hidden_size)
        assert num_toks == [10]

        # Generate must filter dict tokens from initial_tokens and succeed on turn 1 + turn 2 resume.
        import comfy.model_state
        clip_model.model_state = comfy.model_state.ModelState()
        tokens_t1 = [[(t, 1.0) for t in row]]
        out1 = clip_model.generate(
            tokens_t1, do_sample=False, max_length=4, temperature=1.0, top_k=50, top_p=0.9,
            min_p=0.0, repetition_penalty=1.1, seed=42, mtp=False,
        )
        assert 1 <= len(out1) <= 4
        assert all(isinstance(t, int) for t in clip_model.model_state.metadata.get("penalty_tokens", []))

        # Verify text-only checkpoint fails cleanly when given an image.
        tcfg_no_vis = {k: v for k, v in tcfg.items() if k != "vision"}
        m_no_vis = muse.MuseGlimmer(tcfg_no_vis, dtype=torch.float32, device="cpu", operations=comfy.ops.disable_weight_init)
        try:
            m_no_vis.preprocess_embed({"type": "image", "data": img}, torch.device("cpu"))
            raise AssertionError("expected ValueError for text-only checkpoint")
        except ValueError as err:
            assert "vision encoder" in str(err)


def test_full_vlm_prefill_matches_hf_transformers_if_installed():
    import dataclasses
    import pytest
    hf_cfg_mod = pytest.importorskip("transformers.models.muse_glimmer.configuration_muse_glimmer")
    hf_mod = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")

    torch.manual_seed(7)
    vcfg = _tiny_vision_cfg()
    hf_vc = hf_cfg_mod.MuseGlimmerVisionConfig(
        hidden_size=vcfg.hidden_size, intermediate_size=vcfg.intermediate_size,
        num_attention_heads=vcfg.num_attention_heads, num_hidden_layers=vcfg.num_hidden_layers,
        pos_emb_height=vcfg.pos_emb_height, pos_emb_width=vcfg.pos_emb_width, patch_size=vcfg.patch_size,
    )
    hf_full = hf_cfg_mod.MuseGlimmerConfig(
        vision_config=hf_vc.to_dict(),
        image_token_id=10,
        text_config=dict(
            hidden_size=vcfg.text_hidden_size, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=24, vocab_size=300,
            sliding_window=16, rms_norm_eps=1e-5, final_logit_softcapping=20.0,
            layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
            rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
        ),
        out_hidden_size=vcfg.out_hidden_size, projector_hidden_size=vcfg.projector_hidden_size,
    )
    hf_model = hf_mod.MuseGlimmerForConditionalGeneration(hf_full).eval()
    with torch.no_grad():
        for p in hf_model.parameters():
            torch.nn.init.normal_(p, std=0.1)

    tcfg = {
        "vocab_size": 300,
        "hidden_size": vcfg.text_hidden_size,
        "intermediate_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 24,
        "sliding_window": 16,
        "pad_token_id": 0,
        "stop_tokens": [1],
        "vision": dataclasses.asdict(vcfg),
    }
    clip_model = muse.MuseGlimmerClipModel(device="cpu", dtype=torch.float32, model_options={"muse_glimmer_config": tcfg}).eval()
    sd = muse.normalize_state_dict(hf_model.state_dict())
    if "lm_head.weight" in sd:
        sd["model.lm_head.weight"] = sd.pop("lm_head.weight")
    missing, unexpected = clip_model.transformer.load_state_dict(sd, strict=True)
    assert not missing and not unexpected

    # 8x12 image -> 4x6 patches -> 6 merged image tokens spliced between text tokens.
    img = torch.rand(1, 8, 12, 3)
    patches, grid = muse.process_muse_glimmer_image(img, patch_size=vcfg.patch_size, merge_size=vcfg.merge_size, patch_temporal=vcfg.patch_temporal)
    n_img = int((grid[0, 1] // vcfg.merge_size) * (grid[0, 2] // vcfg.merge_size))
    prefix_ids = [2, 15, 20, 3]
    suffix_ids = [4, 25, 30]
    hf_input_ids = torch.tensor([prefix_ids + [10] * n_img + suffix_ids], dtype=torch.long)

    with torch.inference_mode():
        hf_logits = hf_model(input_ids=hf_input_ids, pixel_values=patches, image_grid_thw=grid).logits
        row = prefix_ids + [{"type": "image", "data": img}] + suffix_ids
        embeds, _, _, _ = clip_model.process_tokens([row], torch.device("cpu"))
        hidden, _ = clip_model.transformer.model(None, embeds=embeds)
        comfy_logits = clip_model.transformer._logits(hidden)
    torch.testing.assert_close(comfy_logits, hf_logits, rtol=1e-4, atol=1e-4)


def test_tokenizer_image_placeholders_and_escaping():
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    vocab = {
        "<|pad|>": 0, "<|begin_of_text|>": 1, "<|start|>": 2, "<|message|>": 3, "<|eot|>": 4,
        "<|image_start|>": 5, "<|image_end|>": 6, "<|patch|>": 7, "<|finetune_right_pad|>": 8,
        "describe": 9, "this": 10, "raw": 11,
    }
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens([AddedToken(k, special=True) for k in vocab if k.startswith("<|")])
    tok_json = torch.tensor(list(tok.to_str().encode("utf-8")), dtype=torch.uint8)
    m_tok = muse.MuseGlimmerTokenizer(tokenizer_data={"tokenizer_json": tok_json})

    img1 = torch.zeros(1, 8, 8, 3)
    img2 = torch.ones(1, 8, 8, 3)

    # 1. Single image with default template + user-typed <|patch|> must stay escaped.
    out = m_tok.tokenize_with_weights("describe <|patch|> this", skip_template=False, image=img1)["muse_glimmer"][0]
    ids = [t[0] for t in out]
    img_positions = [i for i, x in enumerate(ids) if isinstance(x, dict)]
    assert len(img_positions) == 1
    p = img_positions[0]
    assert ids[p - 1] == 5 and ids[p + 1] == 6  # <|image_start|> ... <|image_end|>
    assert ids[p]["type"] == "image" and ids[p]["data"].shape == (1, 8, 8, 3)
    assert 7 not in ids  # user-typed <|patch|> was escaped, not left as raw patch token

    # 2. Batched image tensor + continuation turn (no system turn).
    batch_img = torch.cat([img1, img2], dim=0)
    out2 = m_tok.tokenize_with_weights("describe", skip_template=False, is_continuation=True, image=batch_img)["muse_glimmer"][0]
    ids2 = [t[0] for t in out2]
    assert 1 not in ids2  # no <|begin_of_text|> on continuation
    img_dicts = [x for x in ids2 if isinstance(x, dict)]
    assert len(img_dicts) == 2
    assert float(img_dicts[0]["data"].sum()) == 0.0 and float(img_dicts[1]["data"].sum()) > 0.0

    # 3. Raw skip_template=True replaces literal <|patch|> with images in order.
    out3 = m_tok.tokenize_with_weights("raw <|image_start|><|patch|><|image_end|>", skip_template=True, images=[img2])["muse_glimmer"][0]
    ids3 = [t[0] for t in out3]
    assert [isinstance(x, dict) for x in ids3].count(True) == 1
    idx = next(i for i, x in enumerate(ids3) if isinstance(x, dict))
    assert ids3[idx - 1] == 5 and ids3[idx + 1] == 6
    assert float(ids3[idx]["data"].sum()) > 0.0


def test_infer_vision_config_ignores_packed_adapter_width():
    sd = {
        "visual.layers.0.attn.q_proj.weight": torch.zeros((16, 16)),
        "visual.ln_pre.weight": torch.zeros((1536,)),
        "visual.adapter.fc1.weight": torch.zeros((4096, 3072), dtype=torch.uint8),  # packed 4-bit half width
        "visual.projection.weight": torch.zeros((6656, 4096)),
    }
    vc = muse._infer_vision_config(sd)
    assert vc["out_hidden_size"] == 1536 * 2 * 2
    assert vc["projector_hidden_size"] == 4096


def test_vision_encoder_precomputes_per_frame_spans_without_tolist():
    cfg = muse.MuseGlimmerVisionConfig(
        hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
        patch_size=2, patch_temporal=1, merge_size=2, pos_emb_height=4, pos_emb_width=4,
        out_hidden_size=64, projector_hidden_size=32, text_hidden_size=16,
    )
    enc = muse.MuseGlimmerVision(cfg, device="cpu", dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    seen = []
    orig_attn = enc.layers[0].attn.forward

    def spy_attn(x, cos, sin, cu_seqlens, attention):
        assert isinstance(cu_seqlens, tuple)
        seen.append(cu_seqlens)
        return orig_attn(x, cos, sin, cu_seqlens, attention)

    enc.layers[0].attn.forward = spy_attn
    enc.layers[1].attn.forward = spy_attn
    # t=2 frames of 4x4 patches -> two distinct 16-token full_attention spans: (0, 16), (16, 32).
    grid_thw = torch.tensor([[2, 4, 4]], dtype=torch.long)
    patches = torch.randn(32, 3 * 1 * 2 * 2)
    out = enc(patches, grid_thw)
    assert out.shape == (8, 16)
    assert seen[1] == ((0, 16), (16, 32))
