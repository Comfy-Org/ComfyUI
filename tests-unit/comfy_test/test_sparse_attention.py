import asyncio
import inspect
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
import nodes
from comfy_api.latest import io
from comfy.ldm.minimax.model import MiniMaxH3Model, PackedLayout
from comfy_extras import nodes_sparse_attention as sparse


def make_patch(method="spark-attn", **kwargs):
    options = dict(tau=1.3, topk_ratio=0.0 if method == "sol-attn" else 0.2,
                   vsa=method == "vsa", spark_attn=method == "spark-attn",
                   sigma_start=1.0, sigma_end=0.0, min_tokens=0, dense_blocks=set(),
                   sink_conditioning="exact_kv_and_rows", extra_tokens=0, verbose=False)
    options.update(kwargs)
    return sparse.SparseAttnPatch(**options)


def mixed_layout():
    return PackedLayout(3, 5, 16, 16, 4,
                        keyframes=[dict(resolved_frame_index=0, latent=torch.empty(1, 1, 2, 16, 16),
                                        audio_latent=torch.empty(1, 1, 3))],
                        refs=[dict(kind="image", latent_h=4, latent_w=4),
                              dict(kind="video_audio", latent_t=3, latent_h=4, latent_w=4, ref_audio_t=4),
                              dict(kind="audio", ref_audio_t=5),
                              dict(kind="video", latent_t=1, latent_h=4, latent_w=4, ref_audio_t=0)])


def simple_layout(prefix=8, reference=128, target=256):
    # A controllable PackedLayout for exact block/chunk boundary cases.
    layout = PackedLayout.__new__(PackedLayout)
    layout.seq_len = prefix + reference + target
    layout.position_ids = torch.zeros(layout.seq_len, 3, dtype=torch.float64)
    layout.segments = [(0, reference, "ref_img"), (reference, reference + prefix, "audio"),
                       (reference + prefix, layout.seq_len, "video")]
    # Reference rows come first so packing actually changes their positions.
    layout.position_ids[reference // 2:reference, 0] = 1
    layout.signature = (0, 1, 2, 2, prefix)
    return layout


def options(layout):
    return {"minimax_h3_layout": layout, "uuids": ("positive",)}


def test_real_h3_membership_rope_and_inverse():
    layout, patch = mixed_layout(), make_patch()
    mode, plan = patch.joint_plan(options(layout), layout.seq_len, "cpu")
    assert mode == "joint"
    # Only the 3-frame reference joins the target; the 1-frame reference,
    # guide video/audio and both reference/target audio remain outside.
    ref = next((a, b) for a, b, kind in layout.segments if kind == "ref_img" and b - a == 12)
    video = layout.segments[-1][:2]
    outside = [i for i in range(layout.seq_len) if not ref[0] <= i < ref[1] and not video[0] <= i < video[1]]
    expected = outside + list(range(*ref)) + list(range(*video))
    assert plan["src"].tolist() == expected
    assert plan["outside"] == len(outside)
    assert plan["target_start"] == video[0]
    assert torch.equal(plan["src"][video[0]:], torch.arange(video[0], layout.seq_len))
    assert torch.equal(plan["inv"][video[0]:], torch.arange(video[0], layout.seq_len))
    rows = torch.arange(layout.seq_len)
    assert torch.equal(rows[plan["src"]][plan["inv"]], rows)
    rope = torch.arange(layout.seq_len * 4).reshape(1, layout.seq_len, 1, 1, 2, 2)
    reordered = patch.joint_rope_freqs(rope, plan)
    assert torch.equal(reordered, rope[:, expected])
    assert torch.equal(reordered[:, plan["inv"]], rope)
    assert not torch.equal(reordered, rope)
    assert patch.joint_rope_freqs(rope, plan) is reordered
    new_rope = rope + 1
    assert torch.equal(patch.joint_rope_freqs(new_rope, plan), new_rope[:, expected])


@pytest.mark.parametrize("refs", [None, [dict(kind="image", latent_h=4, latent_w=4)] * 2,
                                   [dict(kind="video", latent_t=1, latent_h=4, latent_w=4, ref_audio_t=0)]])
def test_no_temporal_reference_uses_original(refs):
    layout = PackedLayout(3, 5, 16, 16, 4, refs=refs)
    assert make_patch().joint_plan(options(layout), layout.seq_len) == ("original", None)


@pytest.mark.parametrize("method", ["spark-attn", "sol-attn", "sla", "vsa"])
@pytest.mark.parametrize("scope", ["joint-video", "target-video"])
@pytest.mark.parametrize("sink", ["exact_kv", "exact_kv_and_rows", "off"])
def test_scope_gating(method, scope, sink):
    layout = mixed_layout()
    patch = make_patch(method, sparse_scope=scope, sink_conditioning=sink)
    expected = "joint" if method == "spark-attn" and scope == "joint-video" and sink != "off" else "original"
    assert patch.joint_plan(options(layout), layout.seq_len)[0] == expected
    if expected == "original":
        assert not patch.joint_plans


@pytest.mark.parametrize("prefix", [0, 1, 63, 64, 65, 127])
@pytest.mark.parametrize("suffix", [63, 64, 127, 128, 129])
def test_complete_suffix_and_aligned_prefix(prefix, suffix):
    boundary = (prefix + 63) // 64 * 64
    layout = simple_layout(prefix=prefix, reference=2, target=boundary + suffix - prefix - 2)
    mode, plan = make_patch().joint_plan(options(layout), layout.seq_len, "cpu")
    assert mode == ("joint" if suffix >= 128 else "dense")
    if plan is not None:
        assert plan["group_from"] == boundary
        assert 0 <= boundary - plan["outside"] < 64
        assert plan["src"].numel() == layout.seq_len


@pytest.mark.parametrize("invalid", ["missing", "length", "position_shape", "nan", "gap", "overlap", "video_not_last",
                                   "ref_out_of_bounds", "duplicate_video", "empty_segments"])
def test_invalid_layout_declines_joint(invalid):
    layout = simple_layout()
    opts = options(layout)
    if invalid == "missing":
        opts.clear()
    elif invalid == "length":
        layout.seq_len += 1
    elif invalid == "position_shape":
        layout.position_ids = layout.position_ids[:, :2]
    elif invalid == "nan":
        layout.position_ids[0, 0] = float("nan")
    elif invalid in ("gap", "overlap"):
        a, b, kind = layout.segments[1]
        layout.segments[1] = (a + (1 if invalid == "gap" else -1), b, kind)
    elif invalid == "ref_out_of_bounds":
        # Validate before reading the reference's time position.
        layout.segments[0] = (392, 393, "ref_img")
    elif invalid == "duplicate_video":
        layout.segments.append((392, 392, "video"))
    elif invalid == "empty_segments":
        layout.segments = []
    else:
        layout.segments[0] = (0, 128, "video")
        layout.segments[-1] = (136, 392, "ref_img")
    assert make_patch().joint_plan(opts, 392) == ("dense", None)


def test_layout_cache_identity_bound_and_cleanup():
    patch = make_patch()
    layouts = [simple_layout() for _ in range(sparse.JOINT_PLAN_CACHE + 2)]
    for i, layout in enumerate(layouts):
        layout.position_ids[:, 1] += i
    first = layouts[0]
    _, plan = patch.joint_plan(options(first), first.seq_len)
    assert "src" not in plan  # Eligibility does not allocate device views.
    assert patch.joint_plan(options(first), first.seq_len, "cpu")[1] is plan
    for layout in layouts[1:]:
        _, other = patch.joint_plan(options(layout), layout.seq_len, "cpu")
        assert other is not plan
    assert len(patch.joint_plans) == sparse.JOINT_PLAN_CACHE
    _, rebuilt = patch.joint_plan(options(first), first.seq_len, "cpu")
    assert rebuilt is not plan
    patch.joint_rope_freqs(torch.zeros(1, first.seq_len, 1), rebuilt)
    patch.pooled["test"] = object()
    patch.reset()
    assert not patch.joint_plans and not patch.pooled and patch.joint_rope is None


@pytest.mark.parametrize("tokens", [4095, 4096, 4097, 8193])
@pytest.mark.parametrize("sink", ["exact_kv", "exact_kv_and_rows", "off"])
def test_producer_order_sinks_and_statistics(monkeypatch, tokens, sink):
    layout = simple_layout(target=tokens - 136)
    patch = make_patch(sink_conditioning=sink)
    x = torch.arange(tokens, dtype=torch.float32).unsqueeze(1).expand(-1, 128).contiguous()
    rope = x[:, 0].reshape(1, tokens, 1)
    projection = Mock(side_effect=lambda chunk: chunk)
    output = Mock(side_effect=lambda rows: rows)
    attn = SimpleNamespace(heads=1, head_dim=128, qkv_proj=projection, out_proj=output,
                           q_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-6),
                           k_norm=SimpleNamespace(weight=torch.ones(128)))
    calls = []

    def consume(key, chunks, n, heads, freqs, weights, **kwargs):
        projected = torch.cat(list(chunks()))
        assert torch.equal(projected[:, 0], freqs[0, :, 0])
        calls.append((key, kwargs))
        return projected

    monkeypatch.setattr(patch, "sol_attn_chunked", consume)
    for uuids, dtype in [(('positive',), torch.float32), (('negative',), torch.float32),
                         (('positive',), torch.float64)]:
        opts = dict(options(layout), uuids=uuids)
        actual = sparse.h3_sparse_attention(attn, x.to(dtype), rope, opts, patch, 2)
        assert torch.equal(actual, x.to(dtype))
        assert torch.equal(output.call_args.args[0], x.to(dtype))
    assert max(call.args[0].shape[0] for call in projection.call_args_list) <= sparse.PRODUCER_CHUNK
    key, kwargs = calls[0]
    if sink == "off":
        assert key == (2, tokens, ('positive',))
        assert kwargs["key_order_from"] == 0
        assert kwargs["sink_blocks"] == kwargs["sink_q"] == [0, 0]
        assert not patch.joint_plans and patch.joint_rope is None
    else:
        assert kwargs["key_order_from"] == 64
        assert kwargs["sink_blocks"] == [0, 1]
        assert kwargs["sink_q"] == ([0, 1] if sink == "exact_kv_and_rows" else [0, 0])
        assert len({call[0] for call in calls}) == 3
        same_shape = simple_layout(target=tokens - 136)
        sparse.h3_sparse_attention(attn, x, rope, options(same_shape), patch, 2)
        assert calls[-1][0] == key
        assert calls[-1][1]["pooled_cache"] is kwargs["pooled_cache"]
        different = simple_layout(target=tokens - 136)
        different.position_ids[:, 1] += 1
        sparse.h3_sparse_attention(attn, x, rope, options(different), patch, 2)
        assert calls[-1][1]["pooled_cache"] is not kwargs["pooled_cache"]


@pytest.mark.parametrize("prefix, reference", [(8, p - 8) for p in [63, 64, 65, 4095, 4096, 4097, 8193]]
                         + [(8192, 16384), (4100, 16384), (8193, 16384)])
@pytest.mark.parametrize("sink", ["exact_kv", "exact_kv_and_rows"])
def test_contiguous_chunks_are_views_and_only_prefix_is_restored(monkeypatch, prefix, reference, sink):
    target_start = prefix + reference
    layout = simple_layout(prefix=prefix, reference=reference, target=8193)
    patch = make_patch(sink_conditioning=sink)
    n = layout.seq_len
    x = torch.arange(n, dtype=torch.float32).unsqueeze(1).expand(-1, 128).contiguous()
    original_x = x.clone()
    rope = x[:, 0].clone().reshape(1, n, 1)
    original_rope = rope.clone()
    mode, joint = patch.joint_plan(options(layout), n, "cpu")
    assert mode == "joint" and joint["target_start"] == target_start
    assert joint["inv"][:target_start].max() < target_start
    packed_x = x.index_select(0, joint["src"])
    chunks_seen, outputs_seen = [], []

    def project(chunk):
        i = len(chunks_seen) * sparse.PRODUCER_CHUNK
        assert torch.equal(chunk, packed_x[i:i + sparse.PRODUCER_CHUNK])
        expected_ids = joint["src_cpu"][i:i + sparse.PRODUCER_CHUNK]
        start = int(expected_ids[0])
        contiguous = torch.equal(expected_ids, torch.arange(start, start + len(expected_ids)))
        if contiguous:
            assert chunk.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
            assert chunk.storage_offset() == start * 128
            assert joint["chunk_slices"][i // sparse.PRODUCER_CHUNK] == slice(start, start + len(expected_ids))
        else:
            assert chunk.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            assert joint["chunk_slices"][i // sparse.PRODUCER_CHUNK] is None
        chunks_seen.append(chunk.shape[0])
        return chunk

    def consume(key, chunks, rows, heads, freqs, weights, **kwargs):
        projected = torch.cat(list(chunks()))
        assert torch.equal(freqs, rope.index_select(1, joint["src"]))
        # A fresh output allocation, as in Kitchen; full inverse is the oracle.
        out = (projected * 2 + 1).view(1, n, 1, 128)
        outputs_seen.append((out, out.view(n, 128).index_select(0, joint["inv"]),
                             out[:, target_start:].clone()))
        return out

    attn = SimpleNamespace(heads=1, head_dim=128, qkv_proj=project, out_proj=lambda rows: rows,
                           q_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-6),
                           k_norm=SimpleNamespace(weight=torch.ones(128)))
    monkeypatch.setattr(patch, "sol_attn_chunked", consume)
    actual = sparse.h3_sparse_attention(attn, x, rope, options(layout), patch, 0)
    output, expected, target_before = outputs_seen[0]
    assert actual.untyped_storage().data_ptr() == output.untyped_storage().data_ptr()
    assert torch.equal(actual, expected)
    assert torch.equal(actual[target_start:], target_before.view(-1, 128))
    assert torch.equal(x, original_x) and torch.equal(rope, original_rope)
    assert chunks_seen == [min(sparse.PRODUCER_CHUNK, n - i) for i in range(0, n, sparse.PRODUCER_CHUNK)]


def test_chunk_with_contiguous_endpoints_still_gathers_internal_reordering():
    layout = PackedLayout(64, 512, 8, 8, 7,
                          refs=[dict(kind="video", latent_t=8, latent_h=8, latent_w=8, ref_audio_t=0)])
    _, plan = make_patch().joint_plan(options(layout), layout.seq_len, "cpu")
    first = plan["src_cpu"][:sparse.PRODUCER_CHUNK]
    assert first[0] == 0 and first[-1] == sparse.PRODUCER_CHUNK - 1
    assert plan["chunk_slices"][0] is None
    assert all(selection is not None for selection in plan["chunk_slices"][1:])


@pytest.mark.parametrize("scope", ["target-video", "joint-video"])
def test_original_producer_preserves_order_and_rope(monkeypatch, scope):
    layout = PackedLayout(3, 5, 16, 16, 4)  # No reference video.
    patch = make_patch(sparse_scope=scope)
    x = torch.randn(layout.seq_len, 128)
    rope = torch.randn(1, layout.seq_len, 1)
    attn = SimpleNamespace(heads=1, head_dim=128, qkv_proj=lambda chunk: chunk, out_proj=lambda rows: rows,
                           q_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-6),
                           k_norm=SimpleNamespace(weight=torch.ones(128)))

    def consume(key, chunks, n, heads, freqs, weights, **kwargs):
        assert key == (0, layout.seq_len, ('positive',))
        assert freqs is rope
        assert (tuple(kwargs["sink_blocks"]), tuple(kwargs["sink_q"])) == patch.sinks(options(layout), n)
        return torch.cat(list(chunks()))

    monkeypatch.setattr(patch, "sol_attn_chunked", consume)
    assert torch.equal(sparse.h3_sparse_attention(attn, x, rope, options(layout), patch, 0), x)


@pytest.mark.parametrize("target", [8, 256])
@pytest.mark.parametrize("has_previous", [False, True])
def test_generic_hook_cannot_resparsify_joint(monkeypatch, target, has_previous):
    layout, patch = simple_layout(target=target), make_patch()
    q = torch.zeros(1, layout.seq_len, 128)
    dense = Mock(return_value=q)
    previous = Mock(return_value=q) if has_previous else None
    kernel = Mock(side_effect=AssertionError("original-order sparse attention must not run"))
    monkeypatch.setattr(sparse, "_ineligible", lambda *args: None)
    monkeypatch.setattr(sparse.ck, "sol_attn", kernel)
    override = sparse.make_attention_override(patch, previous)
    assert override(dense, q, q, q, 1, transformer_options=options(layout)) is q
    assert (previous if has_previous else dense).call_count == 1
    assert kernel.call_count == 0


@pytest.mark.parametrize("target, expected", [(8, False), (256, True)])
def test_h3_eligibility_uses_same_layout_decision(monkeypatch, target, expected):
    layout = simple_layout(target=target)
    x = SimpleNamespace(shape=(layout.seq_len, 128), dtype=torch.bfloat16, device=torch.device("cuda"))
    monkeypatch.setattr(sparse.ck, "sol_attn_is_available", lambda device: True)
    monkeypatch.setattr(sparse.comfy.model_management, "is_amd", lambda: False)
    assert sparse.h3_eligible(SimpleNamespace(head_dim=128), x, object(), options(layout), make_patch(), 0) == expected


def test_projection_commutes_with_permutation():
    layout, patch = mixed_layout(), make_patch()
    _, plan = patch.joint_plan(options(layout), layout.seq_len, "cpu")
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(layout.seq_len, 8, dtype=torch.float64, generator=generator)
    weight = torch.randn(24, 8, dtype=torch.float64, generator=generator)
    bias = torch.randn(24, dtype=torch.float64, generator=generator)
    before = torch.nn.functional.linear(x[plan["src"]], weight, bias)
    after = torch.nn.functional.linear(x, weight, bias)[plan["src"]]
    torch.testing.assert_close(before, after)


@pytest.mark.parametrize("is_h3", [False, True])
@pytest.mark.parametrize("scope", [None, "joint-video", "target-video"])
@pytest.mark.parametrize("sink", ["exact_kv", "exact_kv_and_rows", "off"])
def test_node_default_and_parameter_plumbing(monkeypatch, is_h3, scope, sink):
    real_patch, captured = sparse.SparseAttnPatch, []

    def capture(**kwargs):
        patch = real_patch(**kwargs)
        captured.append((patch, kwargs["sparse_scope"]))
        return patch

    monkeypatch.setattr(sparse, "SparseAttnPatch", capture)
    diffusion = MiniMaxH3Model.__new__(MiniMaxH3Model) if is_h3 else object()
    if is_h3:
        torch.nn.Module.__init__(diffusion)
        diffusion.blocks = torch.nn.ModuleList()
    clone = Mock(model_options={"transformer_options": {}})
    model = Mock()
    objects = {"diffusion_model": diffusion, "model_sampling": SimpleNamespace(percent_to_sigma=lambda p: 1 - p)}
    model.get_model_object.side_effect = objects.__getitem__
    model.clone.return_value = clone
    kwargs = {} if scope is None else {"sparse_scope": scope}
    sparse.BlockSparseAttention.execute(model, {"selection": "spark-attn", "keep_percent": 20}, 0, 1,
                                       sink_conditioning=sink, **kwargs)
    patch, effective_scope = captured[0]
    assert effective_scope == ((scope or "joint-video") if is_h3 else "target-video")
    assert patch.joint_enabled == (is_h3 and scope != "target-video" and sink != "off")
    if not is_h3:
        # Missing H3 metadata must not send a generic model down the dense fallback.
        assert patch.joint_plan({}, 384) == ("original", None)
        assert "chunked_attention_override" in clone.model_options["transformer_options"]
    assert len(clone.add_callback_with_key.call_args_list) == 2


def test_scope_schema_appends_without_shifting_existing_inputs():
    schema = sparse.BlockSparseAttention.define_schema()
    assert [item.id for item in schema.inputs] == ["model", "selection", "start_percent", "end_percent",
                                                 "dense_blocks", "min_tokens", "extra_tokens",
                                                 "sink_conditioning", "verbose", "sparse_scope"]
    scope = schema.inputs[-1]
    assert scope.default == "joint-video"
    assert scope.optional
    assert scope.options == ["joint-video", "target-video"]
    assert scope.tooltip.startswith("MiniMax-H3 only.")
    assert schema.inputs[-3].default == "exact_kv_and_rows"
    assert inspect.signature(sparse.BlockSparseAttention.execute).parameters["sparse_scope"].default == "joint-video"


@pytest.mark.parametrize("scope", [None, "joint-video", "target-video", "invalid"])
def test_scope_api_validation_and_dispatch(monkeypatch, scope):
    class ModelSource(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="ScopeTestModelSource", inputs=[], outputs=[io.Model.Output()])

        @classmethod
        def execute(cls):
            return io.NodeOutput(None)

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "ScopeTestModelSource", ModelSource)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "BlockSparseAttention", sparse.BlockSparseAttention)
    inputs = {"model": ["model", 0], "selection": "spark-attn", "selection.keep_percent": 20.0,
              "start_percent": 0.0, "end_percent": 1.0, "dense_blocks": "", "min_tokens": 12288,
              "extra_tokens": 0, "sink_conditioning": "exact_kv_and_rows", "verbose": False}
    if scope is not None:
        inputs["sparse_scope"] = scope
    prompt = {"model": {"class_type": "ScopeTestModelSource", "inputs": {}},
              "sparse": {"class_type": "BlockSparseAttention", "inputs": inputs}}
    valid, errors, _ = asyncio.run(execution.validate_inputs("scope-test", prompt, "sparse", {}))
    if scope == "invalid":
        assert not valid
        assert any(error["type"] == "value_not_in_list" and error["extra_info"]["input_name"] == "sparse_scope"
                   for error in errors)
        return
    assert valid, errors
    assert not errors

    model = object()
    apply = Mock(return_value=model)
    monkeypatch.setattr(sparse, "apply_block_sparse_attention", apply)
    execution_list = Mock()
    execution_list.get_cache.return_value = SimpleNamespace(outputs=[[model]])
    values, missing, v3_data = execution.get_input_data(inputs, sparse.BlockSparseAttention, "sparse", execution_list)
    assert not missing
    asyncio.run(execution._async_map_node_over_list("scope-test", "sparse", sparse.BlockSparseAttention, values,
                                                   "execute", v3_data=v3_data))
    apply.assert_called_once()
    assert apply.call_args.args == (model,)
    assert apply.call_args.kwargs["sparse_scope"] == (scope or "joint-video")
    assert apply.call_args.kwargs["sink_conditioning"] == "exact_kv_and_rows"


@pytest.mark.parametrize("change", ["positions", "segments"])
def test_rebuilt_window_statistics_reuse_isolation_and_release(monkeypatch, change):
    patch = make_patch()
    layout = simple_layout()
    n = layout.seq_len
    x, rope = torch.zeros(n, 128), torch.zeros(1, n, 1)
    attn = SimpleNamespace(heads=1, head_dim=128, qkv_proj=lambda chunk: chunk, out_proj=lambda rows: rows,
                           q_norm=SimpleNamespace(weight=torch.ones(128), eps=1e-6),
                           k_norm=SimpleNamespace(weight=torch.ones(128)))
    measured = []

    def kernel(chunks, rows, heads, freqs, weights, *, kmean, vscale, **kwargs):
        measured.append(kmean is None)
        assert (kmean is None) == (vscale is None)
        if kmean is not None:
            torch.testing.assert_close(kmean, torch.ones(1, 128))
            torch.testing.assert_close(vscale, torch.full((1, 128), 2.0))
        return torch.zeros(rows, 128), torch.ones(1, 128), torch.full((1, 128), 2.0)

    monkeypatch.setattr(sparse.ck, "sol_attn_chunked", kernel)

    def run(window, uuids=("positive",), dtype=torch.float32, block=0):
        sparse.h3_sparse_attention(attn, x.to(dtype), rope, dict(options(window), uuids=uuids), patch, block)
        plan = patch.joint_plan(options(window), n)[1]
        return [weakref.ref(t) for pair in plan["pooled"].values() for t in pair]

    original = run(layout)
    del layout  # The forward may discard its PackedLayout after each window.
    rebuilt = simple_layout()
    assert all(a() is b() for a, b in zip(run(rebuilt), original))
    assert measured == [True, False]
    assert len(patch.joint_plans) == 1 and not patch.pooled
    run(rebuilt, uuids=("negative",))
    run(rebuilt, dtype=torch.float64)
    run(rebuilt, block=1)
    assert measured[-3:] == [True, True, True]
    assert len(patch.joint_plan(options(rebuilt), n)[1]["pooled"]) == 4

    distinct = simple_layout()
    assert distinct.signature == rebuilt.signature
    if change == "positions":
        distinct.position_ids[:, 1] += 1
    else:
        a, b, _ = distinct.segments[1]
        distinct.segments[1] = (a, b, "cond_audio")
    run(distinct)
    assert measured[-1] is True
    assert len(patch.joint_plans) == 2
    # Touch the first plan so eviction must use recency rather than insertion order.
    run(rebuilt)
    assert measured[-1] is False
    for i in range(sparse.JOINT_PLAN_CACHE - 1):
        window = simple_layout()
        window.position_ids[:, 2] += i + 1
        retained = run(window)
    assert len(patch.joint_plans) == sparse.JOINT_PLAN_CACHE
    assert all(ref() is not None for ref in original)
    window = simple_layout()
    window.position_ids[:, 2] += 100
    retained = run(window)
    assert all(ref() is None for ref in original)
    assert all(ref() is not None for ref in retained)
    assert not patch.pooled
    patch.reset()
    assert all(ref() is None for ref in retained)
    assert not patch.joint_plans and patch.joint_rope is None


@pytest.mark.parametrize("scope", ["joint-video", "target-video"])
@pytest.mark.parametrize("sink", ["exact_kv", "exact_kv_and_rows", "off"])
@pytest.mark.parametrize("prefix", [1, 63, 64])
def test_short_target_grouping_boundary_declines_both_paths(monkeypatch, scope, sink, prefix):
    layout = PackedLayout(prefix, 1, 2, 2, 0)
    n = layout.seq_len
    patch = make_patch(sparse_scope=scope, sink_conditioning=sink, min_tokens=0)
    boundary = patch.sinks(options(layout), n)[0][1] * sparse.BLOCK_SIZE
    eligible = boundary < n
    monkeypatch.setattr(sparse.comfy.model_management, "is_amd", lambda: False)
    monkeypatch.setattr(sparse.ck, "sol_attn_is_available", lambda *args: True)
    x = SimpleNamespace(shape=(n, 128), dtype=torch.bfloat16, device=torch.device("cuda"))
    attn = SimpleNamespace(head_dim=128)
    assert sparse.h3_eligible(attn, x, object(), options(layout), patch, 0) == eligible
    # The actual block hook must decline before invoking the QKV producer.
    original = Mock(return_value="dense block")
    sparse.make_h3_block_patch(SimpleNamespace(attn=attn), 0, patch)(
        {"img": x, "rope_freqs": object(), "transformer_options": options(layout)},
        {"original_block": original})
    assert ("attention" in original.call_args.args[0]) == eligible

    monkeypatch.setattr(sparse, "_ineligible", lambda *args: None)
    q = torch.zeros(1, n, 128, dtype=torch.bfloat16)
    kernel = Mock(return_value=q.view(1, n, 1, 128))
    monkeypatch.setattr(sparse.ck, "sol_attn", kernel)
    for previous in (None, Mock(return_value=q)):
        dense = Mock(return_value=q)
        result = sparse.make_attention_override(patch, previous)(dense, q, q, q, 1,
                                                               transformer_options=options(layout))
        assert torch.equal(result, q)
        assert (previous if previous is not None else dense).call_count == int(not eligible)
    assert kernel.call_count == (2 if eligible else 0)
    if eligible:
        assert kernel.call_args.kwargs["key_order_from"] == boundary


def test_joint_domain_can_group_a_short_target_with_reference_video(monkeypatch):
    layout = simple_layout(prefix=8, reference=256, target=1)
    patch = make_patch()
    assert patch.sinks(options(layout), layout.seq_len)[0][1] * sparse.BLOCK_SIZE >= layout.seq_len
    monkeypatch.setattr(sparse.comfy.model_management, "is_amd", lambda: False)
    monkeypatch.setattr(sparse.ck, "sol_attn_is_available", lambda *args: True)
    x = SimpleNamespace(shape=(layout.seq_len, 128), dtype=torch.bfloat16, device=torch.device("cuda"))
    assert sparse.h3_eligible(SimpleNamespace(head_dim=128), x, object(), options(layout), patch, 0)


def test_empty_generic_chunked_sequence_declines_before_production():
    chunks = Mock(side_effect=AssertionError("empty sequence must not be projected"))
    pe = torch.empty(1, 1, 0, 1)
    scale = torch.ones(128, dtype=torch.bfloat16)
    assert sparse.make_chunked_override(make_patch())(chunks, 1, pe, scale, scale, 1e-6, {}) is None
    chunks.assert_not_called()
