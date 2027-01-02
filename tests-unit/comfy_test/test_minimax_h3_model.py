import weakref

import pytest
import torch
from torch import nn

import comfy.ops
from comfy.context_windows import IndexListContextWindow
from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout, reference_keep, time_shift_sigma
from comfy.model_base import MiniMaxH3, MiniMaxH3Payload
from comfy.model_sampling import CONST
from comfy.text_encoders.llama import Llama2_, Qwen3VL_8BConfig
from comfy.text_encoders.minimax import IMPORTANCE_LAYER, MiniMaxQwen3VL
from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
from comfy_extras.nodes_minimax_h3 import MiniMaxH3PruneReferences


def make_model(video_output, audio_output):
    model = MiniMaxH3Model.__new__(MiniMaxH3Model)
    nn.Module.__init__(model)
    model.sigma_shift_video = 12.0
    model.sigma_shift_audio = 3.0
    model._forward = lambda *args, **kwargs: [video_output.clone(), audio_output.clone()]
    return model


def test_forward_scales_velocity_to_mask_timestep():
    video_output = torch.full((1, 2, 1, 2, 2), 2.0)
    audio_output = torch.full((1, 2, 2, 3), 3.0)
    video_mask = torch.tensor([[[[[1.0, 0.75], [0.5, 0.25]]]]])
    audio_mask = torch.tensor([[[[1.0, 0.5, 0.25], [0.75, 0.5, 0.0]]]])
    sigma = torch.tensor([0.5])
    clean = torch.arange(video_output.numel(), dtype=torch.float32).reshape_as(video_output)
    model_input = clean + sigma.reshape(1, 1, 1, 1, 1) * video_mask * video_output
    model = make_model(video_output, audio_output)

    out = model(
        [model_input, torch.zeros_like(audio_output)],
        sigma * 1000.0,
        torch.empty(1, 1, 1),
        minimax_payload={"audio_scale": 1.0},
        denoise_mask=video_mask,
        audio_denoise_mask=audio_mask,
    )

    torch.testing.assert_close(out[0], video_output * video_mask)
    torch.testing.assert_close(out[1], audio_output * audio_mask)
    denoised = CONST.calculate_denoised(None, sigma, out[0], model_input)
    torch.testing.assert_close(denoised, clean)


def test_forward_scales_audio_velocity_before_carry_conversion():
    video_output = torch.ones((1, 1, 1, 1, 1))
    audio_output = torch.full((1, 1, 2, 2), 3.0)
    audio_src = torch.full_like(audio_output, 2.0)
    audio_mask = torch.tensor([[[[0.75, 0.5], [0.25, 0.0]]]])
    model = make_model(video_output, audio_output)
    sigma_v = torch.tensor(0.5)
    sigma_a = time_shift_sigma(sigma_v, 12.0, 3.0)
    carry = sigma_a / sigma_v

    out = model(
        [torch.zeros_like(video_output), audio_src],
        sigma_v.reshape(1) * 1000.0,
        torch.empty(1, 1, 1),
        minimax_payload={"audio_scale": 4.0},
        audio_denoise_mask=audio_mask,
    )

    expected = -3.0 * audio_src * carry + (1.0 + 3.0 * sigma_a) * audio_output * audio_mask
    torch.testing.assert_close(out[1], expected)


@pytest.mark.parametrize("conditioning", ["none", "refs", "keyframes"])
def test_embed_and_pack_releases_intermediates(conditioning):
    model = MiniMaxH3Model(
        hidden_size=8, num_layers=0, token_refiner_num_layers=0,
        num_attention_heads=1, attention_head_dim=8, ffn_hidden_size=8,
        latents_dim=2, audio_latents_dim=3, text_dim=5,
        timestep_input_dim=8, time_embed_hidden_size=8, time_embed_dim=8,
        dtype=torch.float32, device="cpu", operations=nn,
    )
    video = torch.randn(1, 2, 1, 4, 6)
    audio = torch.randn(1, 3, 2, 2)
    context = torch.randn(1, 4, 8)
    payload = {}
    if conditioning != "none":
        cond_video = torch.randn_like(video)
        cond_audio = torch.randn(1, 3, 2, 1)
        payload.update(cond_video_latents=[cond_video], cond_audio_latents=[cond_audio])
        if conditioning == "refs":
            payload["refs"] = [{"kind": "image", "latent_h": 4, "latent_w": 6},
                               {"kind": "audio", "ref_audio_t": 1}]
        else:
            payload["keyframes"] = [{"resolved_frame_index": 0, "latent": cond_video,
                                      "audio_latent": cond_audio}]
    layout = PackedLayout(4, 1, 4, 6, 2, refs=payload.get("refs"), keyframes=payload.get("keyframes"))
    outputs, refs = {}, []

    def remember(name):
        def hook(module, inputs, output):
            outputs[name] = output.clone()
            refs.extend([weakref.ref(inputs[0]), weakref.ref(output)])
        return hook

    handles = [model.video_patch_proj.register_forward_hook(remember("video")),
               model.audio_patch_proj.register_forward_hook(remember("audio"))]
    with torch.no_grad():
        packed = model._embed_and_pack(video, audio, context, layout, payload, {})
    for handle in handles:
        handle.remove()

    assert all(ref() is None for ref in refs)
    assert packed.shape == (layout.seq_len, 8)
    assert packed.dtype == torch.float32
    slices = {kind: torch.cat([packed[a:b] for a, b, name in layout.segments if name in kinds])
              for kind, kinds in {"video": {"video", "ref_img", "cond"},
                                  "audio": {"audio", "ref_audio", "cond_audio"},
                                  "text": {"text"}}.items()}
    assert torch.equal(slices["video"], outputs["video"])
    assert torch.equal(slices["audio"], outputs["audio"])
    assert torch.equal(slices["text"], context[0])


def tiny_model(num_layers=0):
    model = MiniMaxH3Model(
        hidden_size=8, num_layers=num_layers, token_refiner_num_layers=0,
        num_attention_heads=1, attention_head_dim=8, ffn_hidden_size=8,
        latents_dim=2, audio_latents_dim=3, text_dim=5,
        timestep_input_dim=8, time_embed_hidden_size=8, time_embed_dim=8, rope_inv_freq_len=1,
        dtype=torch.float32, device="cpu", operations=nn,
    )
    for p in model.parameters():
        nn.init.normal_(p, std=0.5)
    model.rope.inv_freq.fill_(0.5)
    return model.requires_grad_(False)


def test_reference_keep_drops_ratio_of_cells():
    torch.manual_seed(0)
    keep = reference_keep(torch.randn(1, 4, 1, 12, 18), 0.5)
    assert keep.numel() == 27
    assert reference_keep(torch.zeros(1, 4, 1, 12, 18), 0.5).numel() == 27  # a flat picture: every cell ties
    assert reference_keep(torch.randn(1, 4, 1, 12, 18), 1.0).numel() == 0

    # 6 x 9 cells: 2 x 3 tiles of 3 x 3, each giving up its share
    keep = reference_keep(torch.randn(1, 4, 5, 12, 18), 0.7)
    dropped = torch.ones(54, dtype=torch.bool)
    dropped[keep] = False
    assert int(dropped.sum()) == round(0.7 * 54)
    per_tile = dropped.view(2, 3, 3, 3).sum(dim=(1, 3))
    assert set(per_tile.flatten().tolist()) <= {6, 7}


def test_reference_keep_keeps_moving_cells():
    video = torch.zeros(1, 4, 5, 12, 18)
    video[:, :, :, 2:4, 2:4] = torch.randn(1, 4, 5, 1, 1)  # cell (1, 1) changes over time
    assert 1 * 9 + 1 in reference_keep(video, 0.5).tolist()


def pruned_rows(layout, keep, frames):
    # rows of an unpruned image + video reference layout that a layout keeping `keep` cells of both packs
    (a_img, _, _), (a_vid, b_vid, _) = [s for s in layout.segments if s[2] == "ref_img"]
    return torch.cat([torch.arange(a_img), a_img + keep, a_vid + (torch.arange(frames)[:, None] * 6 + keep).flatten(),
                      torch.arange(b_vid, layout.seq_len)])


def test_pruned_references_keep_their_positions():
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6},
            {"kind": "video", "latent_t": 3, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0}]
    keep = torch.tensor([0, 2, 5])
    full = PackedLayout(5, 2, 4, 6, 3, refs=refs)
    pruned = PackedLayout(5, 2, 4, 6, 3, refs=[dict(r, keep=keep) for r in refs])
    rows = pruned_rows(full, keep, 3)

    assert full.cond_rows is None
    assert pruned.seq_len == rows.numel()
    assert torch.equal(pruned.position_ids, full.position_ids[rows])
    assert [k for _, _, k in pruned.segments] == [k for _, _, k in full.segments]
    assert torch.equal(pruned.cond_rows, torch.cat([keep, 6 + (torch.arange(3)[:, None] * 6 + keep).flatten()]))


def test_embed_and_pack_packs_kept_reference_rows():
    model = tiny_model()
    video = torch.randn(1, 2, 1, 4, 6)
    audio = torch.randn(1, 3, 2, 2)
    context = torch.randn(1, 4, 8)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6},
            {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0}]
    payload = {"cond_video_latents": [torch.randn(1, 2, 1, 4, 6), torch.randn(1, 2, 2, 4, 6)], "seed": 3}
    keep = torch.tensor([1, 2, 4])
    full = PackedLayout(4, 1, 4, 6, 2, refs=refs)
    pruned = PackedLayout(4, 1, 4, 6, 2, refs=[dict(r, keep=keep) for r in refs])

    with torch.no_grad():
        packed_full = model._embed_and_pack(video, audio, context, full, payload, {})
        packed = model._embed_and_pack(video, audio, context, pruned, payload, {})

    # the kept rows, condition noise included, are the unpruned ones
    torch.testing.assert_close(packed, packed_full[pruned_rows(full, keep, 2)], rtol=0, atol=0)


def test_reference_keep_spares_important_cells():
    torch.manual_seed(0)
    image = torch.randn(1, 4, 1, 12, 18)
    importance = torch.zeros(6, 9)
    importance[0, :3] = 1.0  # the first three cells
    assert reference_keep(image, 0.5, importance).tolist() == sorted(set(reference_keep(image, 0.5).tolist()) | {0, 1, 2})
    assert reference_keep(image, 0.5, torch.ones(3, 3)).numel() == 54  # a map on another grid is resized to the cells


def tiny_qwen3vl():
    # the layers of a Qwen3-VL text model, and a prompt after <Picture 1>: [2 x 3 tokens] <Video 1>: [2 x 2] [2 x 2]
    config = Qwen3VL_8BConfig(vocab_size=8, hidden_size=32, intermediate_size=32, num_hidden_layers=IMPORTANCE_LAYER + 1,
                              num_attention_heads=4, num_key_value_heads=2)
    config.head_dim = 8
    config.rope_dims = [2, 1, 1]
    te = MiniMaxQwen3VL.__new__(MiniMaxQwen3VL)
    nn.Module.__init__(te)
    te.model = Llama2_(config, device="cpu", dtype=torch.float32, ops=comfy.ops.manual_cast)
    for p in te.parameters():
        nn.init.normal_(p, std=0.5)
    refs = [{"type": "image", "index": 4, "size": 6, "extra": {"grid": torch.tensor([[1, 4, 6]]), "ref": 0}},
            {"type": "image", "index": 13, "size": 4, "extra": {"grid": torch.tensor([[1, 4, 4]]), "ref": 1}},
            {"type": "image", "index": 20, "size": 4, "extra": {"grid": torch.tensor([[1, 4, 4]]), "ref": 1}}]
    for e in refs:
        e["extra"]["deepstack"] = [torch.randn(e["size"], 32) for _ in range(3)]
    return te, refs


def test_reference_importance_matches_the_attention_weights():
    torch.manual_seed(0)
    te, refs = tiny_qwen3vl()
    position_ids = qwen2vl_mrope_position_ids(refs, 29, "cpu")
    hidden = torch.randn(1, 29, 32)

    maps = te.reference_importance(hidden, position_ids, refs)

    layer = te.model.layers[IMPORTANCE_LAYER]
    seen = {}

    def attention(q, k, v, heads, mask=None, skip_reshape=False, **kwargs):
        seen.update(q=q[0], k=k[0].repeat_interleave(2, dim=0))
        return torch.zeros(1, 29, 32)

    layer.self_attn(layer.input_layernorm(hidden), freqs_cis=te.model.compute_freqs_cis(position_ids, "cpu"), optimized_attention=attention)
    scores = seen["q"] @ seen["k"].transpose(1, 2) / 8 ** 0.5
    mass = scores.masked_fill(torch.ones(29, 29, dtype=torch.bool).triu(1), float("-inf")).softmax(-1)[:, 24:].sum(dim=(0, 1))

    def scaled(m):
        low, high = torch.quantile(m.flatten(), torch.tensor([0.01, 0.99]))
        return (m.clamp(low, high) - low) / (high - low + 1e-9)

    assert len(maps) == 2
    torch.testing.assert_close(maps[0], scaled(mass[4:10].view(2, 3)))
    torch.testing.assert_close(maps[1], scaled((mass[13:17] + mass[20:24]).view(2, 2) / 2))


def test_reference_importance_leaves_the_encoding_unchanged():
    torch.manual_seed(0)
    te, refs = tiny_qwen3vl()
    embeds = torch.randn(1, 29, 32)
    untagged = [dict(e, extra={k: v for k, v in e["extra"].items() if k != "ref"}) for e in refs]

    with torch.no_grad():  # the layers write into their input
        plain, _ = te(None, embeds=embeds.clone(), embeds_info=untagged)
        assert te.last_ref_importance is None
        x, _ = te(None, embeds=embeds.clone(), embeds_info=refs)

    torch.testing.assert_close(x, plain, rtol=0, atol=0)
    assert [m.shape for m in te.last_ref_importance] == [(2, 3), (2, 2)]


def test_cached_reference_rows():
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6, "keep": torch.tensor([0, 2, 5]), "cache": torch.tensor([2])},
            {"kind": "video", "latent_t": 3, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0,
             "keep": torch.tensor([0, 2, 5]), "cache": torch.tensor([0, 5])}]
    layout = PackedLayout(5, 2, 4, 6, 3, refs=refs)
    (a, _, _), (b, _, _) = [s for s in layout.segments if s[2] == "ref_img"]
    assert layout.cached_rows == [a + 1] + [b + 3 * frame + i for frame in range(3) for i in (0, 2)]
    assert PackedLayout(5, 2, 4, 6, 3, refs=[{k: v for k, v in r.items() if k != "cache"} for r in refs]).cached_rows is None


def test_prune_references_replaces_an_earlier_cache():
    torch.manual_seed(0)
    refs = [{"kind": "image", "latent": torch.randn(1, 4, 1, 12, 18)}]
    positive = [[torch.zeros(1, 4, 8), {"minimax_refs": refs, "minimax_ref_importance": [torch.ones(6, 9)]}]]
    cached = MiniMaxH3PruneReferences.execute(positive, video_ratio=0.7, image_ratio=0.5, threshold=0.4, cache=True)[0]
    assert cached[0][1]["minimax_refs"][0]["cache"].numel() == 27  # the candidates the prompt spares
    pruned = MiniMaxH3PruneReferences.execute(cached, video_ratio=0.7, image_ratio=0.5, threshold=0.4, cache=False)[0]
    assert "cache" not in pruned[0][1]["minimax_refs"][0]

@pytest.mark.parametrize("patched", [False, True])
def test_reference_cache_reuses_the_first_forward(patched):
    # with a patch on the blocks, the cache is off and every forward streams every row
    torch.manual_seed(0)
    model = tiny_model(num_layers=2)
    x = [torch.randn(1, 2, 1, 4, 6), torch.randn(1, 3, 2, 2)]
    context = torch.randn(1, 4, 8)
    image, video = torch.randn(1, 2, 1, 4, 6), torch.randn(1, 2, 2, 4, 6)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6, "latent": image, "keep": torch.tensor([1, 2, 4, 5])},
            {"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0, "latent": video,
             "keep": torch.tensor([0, 2, 3, 5])}]
    cached = [dict(refs[0], cache=torch.tensor([2, 5])), dict(refs[1], cache=torch.tensor([3]))]
    streams, seen = [], []

    def patch(block):
        # an attention patch the way the sparse attention node installs one
        def attention(h, rope_freqs=None, transformer_options={}):
            seen.append(h.shape[0])
            return block.attn(h, rope_freqs=rope_freqs, transformer_options=transformer_options)

        def run(args, extra):
            streams.append(args["img"].shape[0])
            return extra["original_block"]({**args, "attention": attention})
        return run

    def forward(refs, **payload):
        options = {"patches_replace": {"dit": {("double_block", i): patch(b) for i, b in enumerate(model.blocks)}}} if patched else {}
        return model._forward([t.clone() for t in x], torch.tensor([500.0]), context.clone(), options,
                              minimax_payload=dict(payload, refs=refs, cond_video_latents=[image, video], seed=3))

    calls = []  # (rows in, whether only some of them query) per attention call
    for b in model.blocks:
        b.attn.register_forward_pre_hook(lambda m, args, kwargs: calls.append((args[0].shape[0], kwargs.get("rows") is not None)), with_kwargs=True)
    store = {}
    with torch.no_grad():
        plain = forward(refs)
        first = forward(cached, reference_cache=store)
        later = forward(cached, reference_cache=store)

    for a, b in zip(first, plain):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    n = PackedLayout(4, 1, 4, 6, 2, refs=cached).seq_len
    if patched:
        assert store == {} and streams == seen == [n] * 6 and calls == [(n, False)] * 6
        for a, b in zip(later, plain):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:  # the first forward stores the cached rows' attention inputs, later ones reuse them
        assert sorted(store[None]) == [0, 1] and store[None][0].shape == (2 + 2, 8)
        assert calls == [(n, False)] * 4 + [(n, True)] * 2
        for a, b in zip(later, first):
            torch.testing.assert_close(a, b)

        # each context window fills its own store first
        calls.clear()
        with torch.no_grad():
            for window in ((0,), (1,), (0,)):
                forward(cached, reference_cache=store, reference_window=window)
        assert sorted(k for k in store if k is not None) == [(0,), (1,)] and all(sorted(v) == [0, 1] for v in store.values())
        assert calls == [(n, False)] * 4 + [(n, True)] * 2


def test_sequential_windows_keep_their_own_reference_cache():
    # sequential warmup windows sample without the context handler, and so without the joint pass's causal anchor:
    # the resized payload names the window and its anchor
    torch.manual_seed(0)
    model = tiny_model(num_layers=2)
    base = MiniMaxH3.__new__(MiniMaxH3)
    x = [torch.randn(1, 2, 2, 4, 6), torch.randn(1, 3, 2, 5)]
    context = torch.randn(1, 4, 8)
    # as long as the target, so each window conditions on its own frames of it
    refs = [{"kind": "video", "latent_t": 2, "latent_h": 4, "latent_w": 6, "ref_audio_t": 0, "latent": torch.randn(1, 2, 2, 4, 6),
             "keep": torch.tensor([0, 2, 3, 5]), "cache": torch.tensor([3])}]

    def sample(index_list, anchor=None, **payload):
        audio = base.map_context_window_to_modalities(index_list, [t.shape for t in x], 2)[1]
        window = IndexListContextWindow(index_list, dim=2, total_frames=2,
                                        modality_windows={1: IndexListContextWindow(audio, dim=3, total_frames=x[1].shape[-1])})
        if anchor is not None:
            window.causal_anchor_index = anchor  # the frame before the window, which causal_window_fix adds in the joint pass
        payload = base.resize_cond_for_context_window("minimax_payload", MiniMaxH3Payload(dict(payload, refs=refs, seed=3)), window, x[0], "cpu").cond
        return model._forward([window.get_tensor(x[0]), window.get_window_for_modality(1).get_tensor(x[1])], torch.tensor([500.0]),
                              context.clone(), {}, minimax_payload=payload)

    windows = [([0], None), ([1], None), ([1], 0)]  # the warmup windows, then the joint pass's second window
    store = {}
    with torch.no_grad():
        cached = [sample(w, anchor, reference_cache=store) for w, anchor in windows]
        plain = [sample(w, anchor) for w, anchor in windows]

    assert set(store) == {((0,), None), ((1,), None), ((1,), 0)}
    for c, p in zip(cached, plain):  # each window's first forward stores its own rows
        for a, b in zip(c, p):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
