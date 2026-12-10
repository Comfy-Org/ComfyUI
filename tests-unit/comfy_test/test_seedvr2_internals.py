"""SeedVR2 internals regression tests."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ldm.seedvr.model as seedvr_model  # noqa: E402
import comfy.ldm.seedvr.vae as vae_mod  # noqa: E402
import comfy.ldm.modules.attention as attention  # noqa: E402
import comfy.ops as comfy_ops  # noqa: E402
from comfy.ldm.seedvr.vae import (  # noqa: E402
    causal_norm_wrapper,
    set_norm_limit,
)
from comfy.ldm.seedvr.attention import var_attention_optimized_split  # noqa: E402


_NUM_CHANNELS = 8
_NUM_GROUPS = 4
_TENSOR_SHAPE = (1, 8, 2, 4, 4)


@pytest.fixture(autouse=True)
def _isolate_weight_patches():
    """Keep these tests independent of leaked weight patches.

    ``comfy.ops.CastWeightBiasOp`` holds ``weight_function``/``bias_function`` as *class* level
    lists, so any code that appends to one without first giving the module its own list mutates the
    shared default and every comfy layer created afterwards silently inherits the patch. That is
    what happens when these tests run after tests-unit/comfy_quant in the same process.
    """
    cls = comfy_ops.CastWeightBiasOp
    saved = (list(cls.weight_function), list(cls.bias_function))
    cls.weight_function.clear()
    cls.bias_function.clear()
    try:
        yield
    finally:
        cls.weight_function[:] = saved[0]
        cls.bias_function[:] = saved[1]


_GROUPNORM_SUBCLASSES = [
    pytest.param(comfy_ops.disable_weight_init.GroupNorm, id="disable_weight_init"),
    pytest.param(comfy_ops.manual_cast.GroupNorm, id="manual_cast"),
]


@pytest.mark.parametrize("groupnorm_cls", _GROUPNORM_SUBCLASSES)
def test_seedvr_groupnorm_low_limit_uses_chunked_groupnorm_path(groupnorm_cls):
    real_group_norm = vae_mod.F.group_norm
    set_norm_limit(1e-9)
    try:
        gn = groupnorm_cls(num_channels=_NUM_CHANNELS, num_groups=_NUM_GROUPS)
        gn.eval()

        forward_hook_calls = []

        def _hook(module, inputs, output):
            forward_hook_calls.append(tuple(inputs[0].shape))

        spy_calls = []

        def _group_norm_spy(input_tensor, num_groups_arg, *args, **kwargs):
            spy_calls.append({"num_groups": int(num_groups_arg)})
            return real_group_norm(input_tensor, num_groups_arg, *args, **kwargs)

        handle = gn.register_forward_hook(_hook)
        try:
            with patch.object(vae_mod.F, "group_norm", side_effect=_group_norm_spy):
                out_tensor = causal_norm_wrapper(gn, torch.randn(*_TENSOR_SHAPE))
        finally:
            handle.remove()

        full_calls = len(forward_hook_calls)
        chunked_calls = sum(1 for entry in spy_calls if entry["num_groups"] < _NUM_GROUPS)

        assert tuple(int(s) for s in out_tensor.shape) == _TENSOR_SHAPE
        assert full_calls == 0, (
            f"low-limit GroupNorm gate must NOT take the full-forward path; got full_calls={full_calls}"
        )
        assert chunked_calls > 0, (
            f"low-limit GroupNorm gate must take the chunked path; got chunked_calls={chunked_calls}"
        )
    finally:
        set_norm_limit(None)


def test_seedvr2_7b_swin_attention_forward_uses_optimized_var_attention(monkeypatch):
    dim = 8
    heads = 2
    head_dim = 4
    attn = seedvr_model.NaSwinAttention(
        vid_dim=dim,
        txt_dim=dim,
        heads=heads,
        head_dim=head_dim,
        qk_bias=False,
        qk_norm=comfy_ops.disable_weight_init.RMSNorm,
        qk_norm_eps=1e-6,
        rope_type=None,
        rope_dim=head_dim,
        shared_weights=False,
        window=(2, 1, 1),
        window_method="720pwin_by_size_bysize",
        version=True,
        device="cpu",
        dtype=torch.float32,
        operations=comfy_ops.disable_weight_init,
    )
    generator = torch.Generator(device="cpu").manual_seed(11)
    vid = torch.randn(8, dim, generator=generator)
    txt = torch.randn(3, dim, generator=generator)
    vid_shape = torch.tensor([[2, 2, 2]], dtype=torch.long)
    txt_shape = torch.tensor([[3]], dtype=torch.long)
    calls = []

    def fake_optimized_var_attention(**kwargs):
        calls.append({**kwargs, **{name: kwargs[name].take() for name in ("q", "k", "v")}})
        return calls[-1]["q"]

    monkeypatch.setattr(seedvr_model, "optimized_var_attention", fake_optimized_var_attention)

    vid_out, txt_out = attn(vid, txt, vid_shape, txt_shape, seedvr_model.Cache(disable=True))

    assert tuple(vid_out.shape) == (8, dim)
    assert tuple(txt_out.shape) == (3, dim)
    assert len(calls) == 1
    call = calls[0]
    assert call["preferred_attention"] is attn.comfy_attention
    assert tuple(call["q"].shape) == (14, heads, head_dim)
    assert tuple(call["k"].shape) == (14, heads, head_dim)
    assert tuple(call["v"].shape) == (14, heads, head_dim)
    assert call["heads"] == heads
    assert call["skip_reshape"] is True
    assert call["skip_output_reshape"] is True
    assert call["cu_seqlens_q"] == [0, 7, 14]
    assert call["cu_seqlens_k"] == [0, 7, 14]


def _make_swin_attention(rope_type, dim=16, heads=2, head_dim=8):
    torch.manual_seed(0)
    attn = seedvr_model.NaSwinAttention(
        vid_dim=dim,
        txt_dim=dim,
        heads=heads,
        head_dim=head_dim,
        qk_bias=False,
        qk_norm=comfy_ops.disable_weight_init.RMSNorm,
        qk_norm_eps=1e-6,
        rope_type=rope_type,
        rope_dim=head_dim,
        shared_weights=False,
        window=(2, 2, 2),
        window_method="720pwin_by_size_bysize",
        version=(rope_type == "rope3d"),
        device="cpu",
        dtype=torch.float32,
        operations=comfy_ops.disable_weight_init,
    )
    for param in attn.parameters():
        torch.nn.init.normal_(param, std=0.5)
    return attn


@pytest.mark.parametrize("rope_type", [None, "rope3d", "mmrope3d"])
def test_seedvr2_swin_attention_batched_samples_match_one_at_a_time(rope_type):
    """A batched cond+uncond forward must give each sample its own text tokens."""
    attn = _make_swin_attention(rope_type)
    generator = torch.Generator(device="cpu").manual_seed(3)
    vids = [torch.randn(2, 6, 6, 16, generator=generator), torch.randn(3, 6, 8, 16, generator=generator)]
    txts = [torch.randn(5, 16, generator=generator), torch.randn(7, 16, generator=generator)]

    vid, vid_shape = seedvr_model.flatten(vids)
    txt, txt_shape = seedvr_model.flatten(txts)
    batched_vid, batched_txt = attn(vid, txt, vid_shape, txt_shape, seedvr_model.Cache())

    single_vid, single_txt = [], []
    for one_vid, one_txt in zip(vids, txts):
        vid_i, vid_shape_i = seedvr_model.flatten([one_vid])
        txt_i, txt_shape_i = seedvr_model.flatten([one_txt])
        out_vid, out_txt = attn(vid_i, txt_i, vid_shape_i, txt_shape_i, seedvr_model.Cache())
        single_vid.append(out_vid)
        single_txt.append(out_txt)

    torch.testing.assert_close(batched_vid, torch.cat(single_vid), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(batched_txt, torch.cat(single_txt), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("container_inputs", [False, True])
def test_var_attention_optimized_split_batches_equal_length_windows(monkeypatch, container_inputs):
    heads = 2
    head_dim = 3
    q = torch.arange(36, dtype=torch.float32).reshape(6, heads, head_dim)
    k = q + 100
    v = q + 200
    cu = [0, 2, 4, 6]
    calls = []
    preference = attention.ComfyAttention()
    options = {"block_index": 2}

    def fake_optimized_attention(q_arg, k_arg, v_arg, heads_arg, **kwargs):
        assert kwargs["preferred_attention"] is preference
        assert kwargs["transformer_options"] is options
        q_arg, k_arg, v_arg = q_arg.take(), k_arg.take(), v_arg.take()
        calls.append(tuple(q_arg.shape))
        return q_arg + v_arg

    monkeypatch.setattr(attention, "optimized_attention", fake_optimized_attention)

    inputs = tuple(attention.AttentionTensorContainer(t) for t in (q, k, v)) if container_inputs else (q, k, v)
    out = var_attention_optimized_split(*inputs, heads, cu, cu, skip_reshape=True, skip_output_reshape=True, preferred_attention=preference, transformer_options=options)

    assert calls == [(3, heads, 2, head_dim)], (
        f"equal-length windows must share one batched attention call; got {calls}"
    )
    torch.testing.assert_close(out, q + v, rtol=0, atol=0)


def test_var_attention_optimized_split_calls_dense_backend_per_window(monkeypatch):
    heads = 2
    head_dim = 3
    q = torch.arange(30, dtype=torch.float32).reshape(5, heads, head_dim)
    k = q + 100
    v = q + 200
    cu = [0, 2, 5]
    calls = []

    def fake_optimized_attention(q_arg, k_arg, v_arg, heads_arg, **kwargs):
        q_arg, k_arg, v_arg = q_arg.take(), k_arg.take(), v_arg.take()
        calls.append(
            {
                "q_shape": tuple(q_arg.shape),
                "k_shape": tuple(k_arg.shape),
                "v_shape": tuple(v_arg.shape),
                "heads": heads_arg,
                "kwargs": kwargs,
            }
        )
        return q_arg + v_arg

    monkeypatch.setattr(attention, "optimized_attention", fake_optimized_attention)

    out = var_attention_optimized_split(
        q,
        k,
        v,
        heads,
        cu,
        cu,
        skip_reshape=True,
        skip_output_reshape=True,
    )

    assert tuple(out.shape) == (5, heads, head_dim)
    assert len(calls) == 2
    assert calls[0]["q_shape"] == (1, heads, 2, head_dim)
    assert calls[1]["q_shape"] == (1, heads, 3, head_dim)
    assert all(call["heads"] == heads for call in calls)
    assert all(call["kwargs"]["skip_reshape"] is True for call in calls)
    assert all(call["kwargs"]["skip_output_reshape"] is True for call in calls)
    torch.testing.assert_close(out, q + v, rtol=0, atol=0)


class _AlwaysPackedCache(vae_mod.CausalMemoryCache):
    """Drops the size gate so small tails exercise the packing."""

    def _packable(self, value):
        return torch.is_tensor(value) and value.is_cuda and value.is_contiguous(memory_format=torch.channels_last_3d)


def _cache_tail(channels, frames=2):
    torch.manual_seed(0)
    tail = torch.randn(1, channels, frames, 48, 64, device="cuda") * 2
    tail[:, ::5] *= 20.0  # the per-channel outliers the rotation exists to spread
    return tail.half().contiguous(memory_format=torch.channels_last_3d)


def _rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_causal_memory_cache_holds_unpackable_tails_as_they_are():
    cache = vae_mod.CausalMemoryCache()
    assert not cache._packable(torch.zeros(1, 128, 2, 4, 4)), "cpu tails stay unpacked"
    assert not cache._packable(torch.zeros(4, 8)) and not cache._packable("not a tensor")
    tail = torch.randn(1, 96, 2, 4, 4)
    cache["conv"] = tail
    assert cache.get("conv") is tail and "conv" in cache
    assert cache.pop("conv") is tail and "conv" not in cache
    assert cache.pop("conv", "fallback") == "fallback"
    assert cache.get("missing") is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="tails pack on CUDA")
@pytest.mark.parametrize("channels", [128, 256, 512])
def test_causal_memory_cache_packing_round_trips(channels):
    tail = _cache_tail(channels)
    cache = _AlwaysPackedCache()
    cache["conv"] = tail
    assert "conv" in cache.packed
    restored = cache.get("conv")
    assert restored.shape == tail.shape and restored.dtype == tail.dtype
    assert restored.is_contiguous(memory_format=torch.channels_last_3d)
    assert _rel_err(restored, tail) < 1e-2
    plain = torch.randn(1, 96, 2, 4, 4)
    cache["conv"] = plain   # replaces the packed entry
    assert cache.get("conv") is plain and "conv" not in cache.packed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="offload moves tails between CUDA and host memory")
def test_causal_memory_cache_offload_round_trips_across_slices():
    """Offloaded tails come back exactly as the resident packing returns them, in the order the
    next slice reads them (which the one-ahead prefetch assumes), and free() unpins the host buffers."""
    keys = [f"conv{i}" for i in range(6)]
    tails = {k: _cache_tail(128) for k in keys}
    pinned_before = vae_mod.comfy.model_management.TOTAL_PINNED_MEMORY
    resident = _AlwaysPackedCache()
    offloaded = _AlwaysPackedCache(offload=True)
    for slice_idx in range(3):
        for k in keys:
            resident[k] = tails[k] * (slice_idx + 1)
            offloaded[k] = tails[k] * (slice_idx + 1)
        assert not any(q.is_cuda for q, *_ in offloaded.packed.values()), "offloaded tails stay off the GPU between slices"
        for k in keys:
            a, b = resident.get(k), offloaded.get(k)
            assert b.is_contiguous(memory_format=torch.channels_last_3d)
            assert torch.equal(a, b), f"{k} slice {slice_idx}: offloaded tail differs"
    assert offloaded.pop("conv0") is not None and "conv0" not in offloaded
    offloaded.free()
    assert vae_mod.comfy.model_management.TOTAL_PINNED_MEMORY == pinned_before


@pytest.mark.skipif(not torch.cuda.is_available(), reason="offload moves tails between CUDA and host memory")
def test_causal_memory_cache_offloads_small_tails_and_parked_frames_exactly():
    """Below the packing threshold an offloaded tail goes to the host as it is, like parked frames:
    both come back bit-exact."""
    cache = vae_mod.CausalMemoryCache(offload=True)
    tail = _cache_tail(64)
    cache["conv"] = tail
    assert not cache.packed["conv"][0].is_cuda
    assert torch.equal(cache.pop("conv"), tail)
    frames = list(_cache_tail(128, frames=3).split(1, dim=2))
    keys = cache.park("tail", frames)
    assert all(torch.equal(cache.pop(k), f) for k, f in zip(keys, frames))
    cache.free()


def test_seedvr2_encode_off_cuda_runs_frame_chunks_in_place():
    """Parking frames in host memory is a CUDA copy: off CUDA (CPU, MPS) the channels_last IMAGE
    sd.py hands over is chunked in place, even with host room for the cache."""
    torch.manual_seed(0)
    encoder = vae_mod.Encoder3D(3, 4, (32, 32), layers_per_block=1, norm_num_groups=8, temporal_down_num=1)
    for p in encoder.parameters():
        torch.nn.init.normal_(p, std=0.1)
    x = torch.randn(3, 16, 16, 3).movedim(-1, 1).movedim(1, 0).unsqueeze(0)   # an IMAGE as sd.py hands it over
    assert x.is_contiguous(memory_format=torch.channels_last_3d)
    whole = encoder(x, vae_mod.MemoryState.DISABLED, None, head_frames=None)
    with patch.object(vae_mod, "_offload_caches_for", lambda frame_pixels: True):
        chunked = encoder(x, vae_mod.MemoryState.DISABLED, None, head_frames=1)
    torch.testing.assert_close(chunked, whole)


def _plan(free_gib, tail_gib=1, compiler=True, room_on_host=True, dtype=torch.float16, vram_state="NORMAL_VRAM", latents=80):
    mm = vae_mod.comfy.model_management
    gib = 1024 ** 3
    with patch.object(vae_mod.comfy.model_prefetch, "malloc_graph_enabled", lambda dev: compiler), \
            patch.object(mm, "vram_state", mm.VRAMState[vram_state]), \
            patch.object(mm, "is_device_cuda", lambda dev: True), \
            patch.object(mm, "extra_reserved_memory", lambda: 0), \
            patch.object(vae_mod, "SEEDVR2_SLICE_MEM_HEADROOM", 1.0), \
            patch.object(vae_mod, "_offload_caches_for", lambda frame_pixels: room_on_host):
        return vae_mod._plan_pass(torch.device("cpu"), free_gib * gib, 1, latents, 1 * gib, 1 * gib, tail_gib * gib, dtype)


@pytest.mark.parametrize("plan, slices, compiled, offload", [
    (dict(free_gib=0.5), 0, False, True),                                     # below the floor: as it always ran
    (dict(free_gib=2.5), 0, True, False),                                     # the tails first, nothing left for a slice
    (dict(free_gib=5.0), 3, True, False),
    (dict(free_gib=30.0), vae_mod.SEEDVR2_MAX_SLICE_LATENTS, True, False),
    (dict(free_gib=30.0, latents=2), 2, False, False),                        # fits in one run: no cache
    (dict(free_gib=30.0, dtype=torch.bfloat16), vae_mod.SEEDVR2_MAX_SLICE_LATENTS, False, True),   # only fp16 tails stay on the device
    (dict(free_gib=5.0, compiler=False), vae_mod.SEEDVR2_MAX_SLICE_LATENTS, False, True),          # tails in host memory
    (dict(free_gib=3.0, tail_gib=3, room_on_host=False), 0, False, False),   # tails have no home: the floor
    (dict(free_gib=30.0, vram_state="LOW_VRAM"), 0, False, True),
])
def test_seedvr2_plan(plan, slices, compiled, offload):
    planned, cache = _plan(**plan)
    assert (planned, cache.compiled, cache.offload) == (slices, compiled, offload)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the buffered convs run fp16 on CUDA")
def test_seedvr2_slice_length_does_not_change_the_result():
    """The caches carry a causal stage across slices and GroupNorm is per frame, so how many frames run
    at once leaves only fp16 rounding: three summed taps round differently from one conv."""
    class Unpacked(vae_mod.CausalMemoryCache):
        def _packable(self, value):
            return False

    torch.manual_seed(0)
    vae = vae_mod.VideoAutoencoderKLWrapper()
    for name, p in vae.named_parameters():   # small enough that nothing overflows fp16 through the whole network
        if p.dim() >= 2:
            torch.nn.init.normal_(p, std=0.01)
        else:
            p.data.fill_(1.0 if "norm" in name else 0.0)
    vae = vae.to("cuda", torch.float16)
    vae.device = torch.device("cuda")
    vae.current_patcher = SimpleNamespace(get_free_memory=lambda device: 0)
    z = torch.randn(1, 16, 7, 16, 24, device="cuda", dtype=torch.float16)
    x = torch.randn(1, 3, 13, 64, 96, device="cuda", dtype=torch.float16)

    def run(fn, data, slices, **cache):
        with patch.object(vae_mod, "_plan_pass", lambda *a: (slices, Unpacked(**cache))):
            return fn(data).float()

    for fn, data in ((vae.slicing_decode, z), (vae.slicing_encode, x)):
        reference = run(fn, data, 0)
        assert torch.isfinite(reference).all()
        for slices in (1, 2, 4):
            torch.testing.assert_close(run(fn, data, slices), reference, rtol=0, atol=1e-2)
            torch.testing.assert_close(run(fn, data, slices, compiled=True), reference, rtol=0, atol=1e-2)


def _ring(cache, key):
    frames = []
    cache.for_each_frame(key, lambda i, frame: frames.append(frame.clone()))
    return torch.cat(frames, dim=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ring entries pack and offload on CUDA")
def test_causal_memory_cache_frame_ring_keeps_the_last_frames():
    """push_frames extends a key's tail one frame at a time; for_each_frame reads the last `keep`
    frames in order, retired frames are dropped, and a plain assignment replaces the ring."""
    cache = _AlwaysPackedCache(offload=True)
    frames = [f.contiguous(memory_format=torch.channels_last_3d) for f in _cache_tail(128, frames=4).split(1, dim=2)]
    cache.push_frames("conv", torch.cat(frames[:2], dim=2), keep=2)
    assert "conv" in cache
    assert _rel_err(_ring(cache, "conv"), torch.cat(frames[:2], dim=2)) < 1e-2
    cache.push_frames("conv", frames[2], keep=2)          # one new frame: one packed entry
    assert len(cache._rings["conv"]) == 2
    assert _rel_err(_ring(cache, "conv"), torch.cat(frames[1:3], dim=2)) < 1e-2
    cache.push_frames("conv", frames[3], keep=2)
    assert len(cache.plain) + len(cache.packed) == 2, "retired frames must be dropped, not accumulated"
    cache["conv"] = frames[0]                              # plain assignment replaces the ring
    assert "conv" not in cache._rings and cache.get("conv").shape == frames[0].shape
    assert len(cache.plain) + len(cache.packed) == 1
    cache.free()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="ring entries are CUDA frames")
@pytest.mark.parametrize("offload", [False, True])
def test_causal_memory_cache_push_frames_copies_out_of_the_callers_buffer(offload):
    """Frames too small to pack are pushed as views of the conv's padded buffer; held as views they
    would keep the whole buffer alive, and the caller reuses it once the push returns."""
    cache = vae_mod.CausalMemoryCache(offload=offload)
    buf = _cache_tail(64, frames=4)
    expected = buf[:, :, -2:].clone()
    cache.push_frames("conv", buf[:, :, -2:], keep=2)
    buf.zero_()
    if not offload:
        assert all(t.untyped_storage().data_ptr() != buf.untyped_storage().data_ptr() for t in cache.plain.values())
    assert torch.equal(_ring(cache, "conv"), expected)
    cache.free()


def _half_cuda(module):
    torch.manual_seed(0)
    for p in module.parameters():
        torch.nn.init.normal_(p, std=0.1)
    return module.to("cuda", torch.float16)


def _slices(channels, frames, h, w):
    """fp16 activations for consecutive slices; the reference runs them NCDHW, which takes the eager
    path. Sized so the fp16-accumulate runs reach the kitchen conv, which leaves small launches to cuDNN."""
    torch.manual_seed(1)
    return [torch.randn(1, channels, t, h, w, device="cuda", dtype=torch.float16) for t in frames]


def _states(n):
    return [vae_mod.MemoryState.INITIALIZING] + [vae_mod.MemoryState.ACTIVE] * (n - 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the buffered convs run fp16 on CUDA")
@pytest.mark.parametrize("fp16acc", [False, True])
@pytest.mark.parametrize("temporal_down", [False, True])
def test_seedvr2_downsample_buffered_matches_padded_conv(temporal_down, fp16acc, monkeypatch):
    """The buffered downsampler writes into the conv's buffer with its own right/bottom border in
    place of F.pad; across slices it must match the pad-then-conv path and its cache."""
    down = _half_cuda(vae_mod.Downsample3D(16, temporal_down=temporal_down))
    slices = _slices(16, (9, 8) if temporal_down else (5, 4), h=160, w=160)
    ref_cache, cache = vae_mod.CausalMemoryCache(), vae_mod.CausalMemoryCache()
    for x, state in zip(slices, _states(len(slices))):
        ref = down.run([x], state, ref_cache)
        with monkeypatch.context() as m:
            m.setattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", fp16acc, raising=False)
            got = down.run([x.contiguous(memory_format=torch.channels_last_3d)], state, cache)
        assert got.shape == ref.shape
        assert _rel_err(got, ref) < (2e-3 if fp16acc else 1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the buffered convs run fp16 on CUDA")
@pytest.mark.parametrize("fp16acc", [False, True])
def test_seedvr2_upsample_per_frame_matches_whole_slice(fp16acc, monkeypatch):
    """The decoder's last temporal upsampler runs a latent frame at a time through frames(); its
    output frames, and the whole-slice buffered run, must match the eager shuffle-then-conv path."""
    up = _half_cuda(vae_mod.Upsample3D(16, temporal_up=True))
    slices = _slices(16, (1, 1, 1), h=64, w=64)
    caches = [vae_mod.CausalMemoryCache() for _ in range(3)]
    for x, state in zip(slices, _states(len(slices))):
        ref = up.run([x], state, caches[0])
        x = x.contiguous(memory_format=torch.channels_last_3d)
        with monkeypatch.context() as m:
            m.setattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", fp16acc, raising=False)
            whole = up.run([x], state, caches[1])
            per_frame = torch.cat([box.pop() for box in up.frames([x], state, caches[2])], dim=2)
        for got in (whole, per_frame):
            assert got.shape == ref.shape
            assert _rel_err(got, ref) < (2e-3 if fp16acc else 1e-3)


def _make_block(is_last_layer, dim=16, heads=2, head_dim=8):
    torch.manual_seed(0)
    block = seedvr_model.NaMMSRTransformerBlock(
        vid_dim=dim, txt_dim=dim, emb_dim=dim * 6, heads=heads, head_dim=head_dim,
        expand_ratio=2, norm=comfy_ops.disable_weight_init.RMSNorm, norm_eps=1e-6,
        ada=seedvr_model.AdaSingle, qk_bias=False, qk_norm=comfy_ops.disable_weight_init.RMSNorm,
        mlp_type="normal", shared_weights=False, rope_type="mmrope3d", rope_dim=head_dim,
        is_last_layer=is_last_layer, window=(2, 2, 2), window_method="720pwin_by_size_bysize",
        version=False, device="cpu", dtype=torch.float32,
        operations=comfy_ops.disable_weight_init,
    )
    for param in block.parameters():
        torch.nn.init.normal_(param, std=0.5)
    return block


@pytest.mark.parametrize("is_last_layer", [False, True])
def test_seedvr2_norm_ada_in_matches_unfused_norm_then_modulate(is_last_layer):
    """The fused norm+modulate must agree with norm() then ada() on BOTH branches.

    The last block's attn_norm normalizes txt while its ada modulates vid alone, so a fused path
    that lets ada carry the norm hands attention an unnormalized txt to read as K/V.
    """
    block = _make_block(is_last_layer)
    generator = torch.Generator(device="cpu").manual_seed(5)
    vid = torch.randn(12, 16, generator=generator) * 30.0
    txt = torch.randn(7, 16, generator=generator) * 30.0
    emb = torch.randn(1, 16 * 6, generator=generator)

    for norm, layer in ((block.attn_norm, "attn"), (block.mlp_norm, "mlp")):
        ada_kwargs = {
            "emb": emb,
            "hid_len": seedvr_model.MMArg(torch.tensor([12]), torch.tensor([7])),
            "cache": seedvr_model.Cache(),
            "branch_tag": seedvr_model.MMArg("vid", "txt"),
        }
        fused_vid, fused_txt = block._norm_ada_in(norm, vid.clone(), txt.clone(), layer, ada_kwargs)

        ada_kwargs["cache"] = seedvr_model.Cache()
        ref_vid, ref_txt = norm(vid.clone(), txt.clone())
        ref_vid, ref_txt = block.ada(ref_vid, ref_txt, layer=layer, mode="in", **ada_kwargs)

        torch.testing.assert_close(fused_vid, ref_vid, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            fused_txt, ref_txt, rtol=1e-4, atol=1e-4,
            msg=lambda m: f"{layer} txt branch diverged (is_last_layer={is_last_layer}):\n{m}",
        )


def test_seedvr2_vid_out_ada_reuses_the_block_attn_modulation():
    """``vid_out_ada`` has layers=["out"], so its own slice of a 6*dim embedding is twice as wide
    as hid. Upstream survives that because its cache key collides with the blocks' "attn" entry and
    it silently takes theirs; the released 3B weights were exported against that aliasing."""
    dim = 16
    torch.manual_seed(0)
    block_ada = seedvr_model.AdaSingle(dim=dim, emb_dim=dim * 6, layers=["attn", "mlp"])
    out_ada = seedvr_model.AdaSingle(dim=dim, emb_dim=dim * 6, layers=["out"], modes=["in"])
    for module in (block_ada, out_ada):
        for param in module.parameters():
            torch.nn.init.normal_(param, std=0.1)

    generator = torch.Generator(device="cpu").manual_seed(1)
    emb = torch.randn(1, dim * 6, generator=generator)
    hid_len = torch.tensor([9])
    cache = seedvr_model.Cache()

    block_ada(torch.randn(9, dim, generator=generator), emb=emb, layer="attn", mode="in",
              cache=cache, branch_tag="vid", hid_len=hid_len)
    assert "emb_repeat_0_vid" in cache.cache

    hid = torch.randn(9, dim, generator=generator)
    out = out_ada(hid.clone(), emb=emb, layer="out", mode="in",
                  cache=cache, branch_tag="vid", hid_len=hid_len)

    shiftA, scaleA, _ = cache.cache["emb_repeat_0_vid"].unbind(-1)
    expected = hid * (scaleA + out_ada.out_scale) + (shiftA + out_ada.out_shift)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("padding", [(0, 0, 0, 0, 0, 0), (1, 1, 1, 1, 0, 0), (1, 2, 0, 1, 3, 0)])
@pytest.mark.parametrize("concat_dim", [2, 3])
@pytest.mark.parametrize("with_cache", [False, True])
def test_seedvr2_padded_input_matches_cat_then_pad(padding, concat_dim, with_cache):
    """``_padded_input`` replaces cat-then-F.pad with one buffer; it must be value-identical, a
    no-op when there is nothing to add, and cast a cache of another dtype where cat would raise."""
    generator = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(1, 8, 4, 5, 6, generator=generator)
    cache = None
    if with_cache:
        shape = list(x.shape)
        shape[concat_dim] = 2
        cache = torch.randn(*shape, generator=generator).to(torch.float16)

    got = vae_mod.InflatedCausalConv3d._padded_input(x, cache, padding, concat_dim)

    reference = x if cache is None else torch.cat([cache.to(x.dtype), x], dim=concat_dim)
    reference = torch.nn.functional.pad(reference, padding, mode="constant", value=0.0)
    assert got.dtype == x.dtype and got.shape == reference.shape
    torch.testing.assert_close(got, reference, rtol=0, atol=0)
    if cache is None and not any(padding):
        assert got is x


def _reference_group_norm(norm, x, silu):
    """What causal_norm_wrapper computes: per-frame statistics via the (b*t, c, h, w) view."""
    b, c, t, h, w = x.shape
    out = torch.nn.functional.group_norm(
        x.transpose(1, 2).reshape(b * t, c, h, w), norm.num_groups, norm.weight, norm.bias, norm.eps,
    )
    if silu:
        out = torch.nn.functional.silu(out)
    return out.reshape(b, t, c, h, w).transpose(1, 2)


@pytest.mark.parametrize("silu", [False, True])
def test_seedvr2_causal_norm_wrapper_silu_matches_norm_then_silu(silu):
    """The silu flag must fold in exactly, on whichever path this machine takes."""
    torch.manual_seed(0)
    norm = comfy_ops.disable_weight_init.GroupNorm(4, 16, eps=1e-6, affine=True)
    torch.nn.init.normal_(norm.weight, mean=1.0, std=0.2)
    torch.nn.init.normal_(norm.bias, std=0.2)
    x = torch.randn(1, 16, 3, 5, 7)

    got = causal_norm_wrapper(norm, x, silu=silu)

    torch.testing.assert_close(got, _reference_group_norm(norm, x, silu), rtol=1e-5, atol=1e-6)


def _decode_estimate(frames, height, width, dtype=torch.float16, batch=1, offload=True):
    """Whether the caches can be pinned in host memory depends on the machine's RAM; the measured
    floors are with them offloaded, so the test decides it instead of the machine."""
    wrapper = vae_mod.VideoAutoencoderKLWrapper.__new__(vae_mod.VideoAutoencoderKLWrapper)
    latent_t = (frames - 1) // 4 + 1
    with patch.object(vae_mod, "_offload_caches_for", lambda frame_pixels: offload):
        return wrapper.comfy_memory_used_decode((batch, 16, latent_t, height // 8, width // 8), dtype)


def test_seedvr2_decode_estimate_charges_resident_caches_without_offload():
    """Without room to pin the caches in host memory they stay on the GPU, and the estimate says so."""
    resident = _decode_estimate(21, 1080, 1920, offload=False) - _decode_estimate(21, 1080, 1920)
    assert resident == 1080 * 1920 * vae_mod.SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL


def _encode_estimate(frames, height, width, dtype=torch.float16, batch=1):
    wrapper = vae_mod.VideoAutoencoderKLWrapper.__new__(vae_mod.VideoAutoencoderKLWrapper)
    return wrapper.comfy_memory_used_encode((batch, 3, frames, height, width), dtype)


def test_seedvr2_decode_estimate_is_flat_in_clip_length():
    """Slicing bounds the working set and the decoded frames go straight to sd.py's output buffer
    off the GPU, so clip length must not move the estimate: charging it per frame sent long clips to
    the reliable-estimate tiled path (about 1.75x slower) for memory they never use."""
    assert _decode_estimate(241, 1080, 1920) == _decode_estimate(9, 1080, 1920)


@pytest.mark.parametrize("frames, height, width, measured_gib", [
    (9, 480, 864, 1.51),
    (21, 720, 1280, 3.01),
    (9, 864, 1536, 4.01),
    (21, 1080, 1920, 6.26),
    (9, 2160, 3840, 23.98),
])
def test_seedvr2_decode_estimate_tracks_measured_peak(frames, height, width, measured_gib):
    """The least free VRAM (to 0.5 GiB) an untiled decode ran in under cudaMallocAsync, RTX 5090;
    the estimate should sit just above it, never under it."""
    estimate_gib = _decode_estimate(frames, height, width) / 1024 ** 3
    assert estimate_gib >= measured_gib, (
        f"estimate {estimate_gib:.2f} GiB under-reports the measured {measured_gib:.2f} GiB peak"
    )
    assert estimate_gib < measured_gib * 1.35, (
        f"estimate {estimate_gib:.2f} GiB is far above the measured {measured_gib:.2f} GiB peak"
    )


@pytest.mark.parametrize("frames, height, width, measured_gib", [
    (9, 480, 864, 1.51),
    (21, 720, 1280, 2.51),
    (9, 864, 1536, 3.01),
    (21, 1088, 1920, 5.01),
    (9, 2160, 3840, 19.73),
])
def test_seedvr2_encode_estimate_tracks_measured_floor(frames, height, width, measured_gib):
    """Same measurement as the decode table; slicing and the frame-chunked head keep an encode flat
    in clip length, so the estimate must not grow with it."""
    estimate = _encode_estimate(frames, height, width)
    assert measured_gib <= estimate / 1024 ** 3 < measured_gib * 1.35
    assert _encode_estimate(frames * 10, height, width) == estimate


@pytest.mark.parametrize("dtype, decode_factor, encode_factor", [(torch.bfloat16, 5, 3), (torch.float32, 10, 6)])
def test_seedvr2_estimates_scale_for_the_eager_path(dtype, decode_factor, encode_factor):
    """Only fp16 runs the channels-last path the figures are fitted on; bf16 and fp32 run the eager
    path, measured at 2.4-5x (bf16) and 4-8.4x (fp32) the fp16 estimate. A batch is run a video at a
    time, so the estimate is per video."""
    assert _decode_estimate(21, 720, 1280, dtype) / _decode_estimate(21, 720, 1280) == pytest.approx(decode_factor)
    assert _encode_estimate(21, 720, 1280, dtype) / _encode_estimate(21, 720, 1280) == pytest.approx(encode_factor)
    assert _decode_estimate(21, 720, 1280, dtype, batch=3) == _decode_estimate(21, 720, 1280, dtype)
    assert _encode_estimate(21, 720, 1280, dtype, batch=3) == _encode_estimate(21, 720, 1280, dtype)
    assert _tile_side(8, dtype) < _tile_side(8)


def test_seedvr2_batch_runs_a_video_at_a_time():
    """The buffered convs and the estimates are per video: a batch is split before slicing, and the
    slices land back in their video's place (in the preallocated output too)."""
    vae = vae_mod.VideoAutoencoderKLWrapper.__new__(vae_mod.VideoAutoencoderKLWrapper)
    vae.slicing_sample_min_size = vae.slicing_latent_min_size = 2
    vae.device = torch.device("cpu")   # encode() and decode() set it before slicing
    vae.encoder = vae.decoder = None
    vae.current_patcher = SimpleNamespace(get_free_memory=lambda device: 0)
    seen = []

    def run(x, memory_state=vae_mod.MemoryState.DISABLED, memory_cache=None, **_):
        seen.append(x.size(0))
        return x[:, :3].clone()
    vae._decode = vae._encode = run
    z = torch.randn(2, 16, 7, 4, 4)
    torch.testing.assert_close(vae.slicing_decode(z), z[:, :3], rtol=0, atol=0)
    out = torch.empty(2, 3, 7, 4, 4)
    assert vae.slicing_decode(z, output_buffer=out) is out
    torch.testing.assert_close(out, z[:, :3], rtol=0, atol=0)
    torch.testing.assert_close(vae.slicing_encode(z), z[:, :3], rtol=0, atol=0)
    assert set(seen) == {1}


def test_seedvr2_encode_accepts_the_chunked_io_device_kwarg():
    """``comfy_has_chunked_io`` is one flag for both directions: sd.py leaves the pixels where they
    are and calls ``encode(x, device=...)``, so encode must take it and move the data itself."""
    sig = inspect.signature(vae_mod.VideoAutoencoderKLWrapper.encode)
    assert "device" in sig.parameters, "encode must accept the chunked-io device kwarg"
    assert sig.parameters["device"].default is None, "device must be optional"
    # the wrapper claims the protocol, so both sides of it have to exist
    assert vae_mod.VideoAutoencoderKLWrapper.comfy_has_chunked_io is True
    assert hasattr(vae_mod.VideoAutoencoderKLWrapper, "decode_output_shape")
    assert "output_buffer" in inspect.signature(vae_mod.VideoAutoencoderKLWrapper.decode).parameters


def test_seedvr2_decode_output_shape_matches_decode():
    """sd.py preallocates from this; it must equal what decode() returns (frames from the 4n+1
    rule, spatial 8x, cropped to even) for both latent layouts."""
    wrapper = vae_mod.VideoAutoencoderKLWrapper.__new__(vae_mod.VideoAutoencoderKLWrapper)
    wrapper.spatial_downsample_factor = 8
    assert wrapper.decode_output_shape((1, 16, 6, 90, 160)) == (1, 3, 21, 720, 1280)
    assert wrapper.decode_output_shape((1, 16, 1, 135, 240)) == (1, 3, 1, 1080, 1920)
    assert wrapper.decode_output_shape((2, 16 * 3, 45, 81)) == (2, 3, 9, 360, 648)
    assert wrapper.decode_output_shape((1, 16, 2, 13, 13)) == (1, 3, 5, 104, 104)
    assert vae_mod.VideoAutoencoderKLWrapper.comfy_has_chunked_io is True


def _tile_side(free_gib, dtype=torch.float16, offload=True):
    wrapper = vae_mod.VideoAutoencoderKLWrapper.__new__(vae_mod.VideoAutoencoderKLWrapper)
    wrapper.spatial_downsample_factor = 8
    with patch.object(vae_mod, "_offload_caches_for", lambda frame_pixels: offload):
        return wrapper.preferred_decode_tile(free_gib * 1024 ** 3, dtype)


def test_seedvr2_tile_side_tracks_free_memory_within_bounds():
    """Grows with free memory, stays inside [min, max] on whole latent blocks, and the tile it
    picks is predicted to fit the memory it was sized against."""
    assert _tile_side(0.1) == vae_mod.SEEDVR2_MIN_TILE_LATENT
    assert _tile_side(10_000) == vae_mod.SEEDVR2_MAX_TILE_LATENT
    assert _tile_side(3) < _tile_side(30)
    assert _tile_side(30) * 8 >= 512
    for free in (2, 4, 8, 16, 24, 32, 80):
        side = _tile_side(free)
        assert vae_mod.SEEDVR2_MIN_TILE_LATENT <= side <= vae_mod.SEEDVR2_MAX_TILE_LATENT and side % 8 == 0
        if side != vae_mod.SEEDVR2_MIN_TILE_LATENT:
            predicted = (side * 8) ** 2 * vae_mod.SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL + vae_mod.SEEDVR2_DECODE_FIXED_BYTES
            assert predicted <= free * 1024 ** 3


def test_seedvr2_tile_side_counts_resident_caches_without_offload():
    """With no room to pin the caches they stay on the GPU, and the chosen tile must still fit with them."""
    assert _tile_side(8, offload=False) < _tile_side(8), "the resident caches must shrink the tile"
    per_pixel = vae_mod.SEEDVR2_DECODE_BYTES_PER_FRAME_PIXEL + vae_mod.SEEDVR2_CACHE_BYTES_PER_FRAME_PIXEL
    for free in (8, 16, 32):
        side = _tile_side(free, offload=False)
        assert side <= _tile_side(free)
        predicted = (side * 8) ** 2 * per_pixel + vae_mod.SEEDVR2_DECODE_FIXED_BYTES
        assert predicted <= free * 1024 ** 3 * vae_mod.SEEDVR2_TILE_MEM_HEADROOM
