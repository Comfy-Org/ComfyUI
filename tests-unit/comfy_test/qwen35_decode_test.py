import json
import types

import comfy_kitchen
import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.lora  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.model_state  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.model_patcher import ModelPatcher  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy.text_encoders.llama import MLP, RMSNorm  # noqa: E402
from comfy.text_encoders.token_stream import stream_generated_tokens  # noqa: E402


def _mlp(merged):
    config = types.SimpleNamespace(hidden_size=16, intermediate_size=24, mlp_activation="silu", merged_mlp=merged)
    mlp = MLP(config, dtype=torch.float32, ops=comfy.ops.manual_cast)
    for p in mlp.parameters():
        p.data = torch.randn_like(p)
    return mlp


def _norm(add):
    norm = RMSNorm(16, eps=1e-6, add=add, dtype=torch.float32)
    norm.weight.data = torch.randn(16) * 0.1
    return norm


def test_mlp_folded_norm_matches_eager_norm():
    torch.manual_seed(0)
    x = torch.randn(1, 3, 16)
    for merged in (False, True):
        mlp = _mlp(merged)
        assert set(mlp.state_dict()) == (
            {"gate_up_proj.weight", "down_proj.weight"} if merged else
            {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
        )
        for add in (False, True):
            norm = _norm(add)
            assert torch.equal(mlp(x, norm=norm), mlp(norm(x)))


def test_combined_gate_up_declines_without_running_split_or_activation():
    mlp = _mlp(False)
    combined = mlp.combined_gate_up
    x = torch.randn(2, 16)
    original = x.clone()
    assert combined.forward(x) is NotImplemented
    # An unsupported request must escape to the model, not enter the eager
    # activation fallback (which would reject this activation name).
    assert comfy.ops.linear_input_act(combined, x, "model_owned_activation") is NotImplemented
    assert torch.equal(x, original)
    assert [name for name, _ in mlp.named_modules()] == ["", "gate_proj", "up_proj", "down_proj"]


def test_w6a8_packed_and_combined_on_hit_including_lora():
    if not comfy.memory_management.aimdo_enabled or not torch.cuda.is_available():
        pytest.skip("requires initialized CUDA DynamicVRAM")

    torch.manual_seed(53)
    device = torch.device("cuda:0")
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16)

    class Projections(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = ops.Linear(512, 96, bias=False)
            self.b = ops.Linear(512, 160, bias=False)
            self.c = ops.Linear(512, 128, bias=False)
            for layer in (self.a, self.b, self.c):
                weight = QuantizedTensor.from_float(
                    torch.randn(layer.out_features, 512, dtype=torch.bfloat16) * 0.03,
                    "AsymW4A8Int8Layout", bits=6, convrot_groupsize=256,
                )
                layer.weight = torch.nn.Parameter(weight, requires_grad=False)
                layer.quant_format = "w6a8_int8"
                layer.layout_type = weight.layout_cls
                layer.comfy_gemv_optimized = True
            self.combined = comfy.ops.CombinedLinear((self.a, self.b))
            self.combined.comfy_gemv_optimized = True

        def get_dynamic_vram__units(self):
            return [self], []

        def forward(self, x):
            ab = self.combined.forward(x)
            if ab is NotImplemented:
                ab = torch.cat((self.a(x), self.b(x)), dim=-1)
            return torch.cat((ab, self.c(x)), dim=-1)

    model = Projections()
    members = (model.a, model.b, model.c)
    canonical = [s.weight.dequantize().to(device) for s in members]
    base = comfy.model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
    tensors = {}
    for name in ("a", "c"):
        tensors[f"{name}.lora_up.weight"] = torch.randn(getattr(model, name).out_features, 4) * 0.1
        tensors[f"{name}.lora_down.weight"] = torch.randn(4, 512) * 0.1
    patches = comfy.lora.load_lora(tensors, {"a": "a.weight", "c": "c.weight"})
    lora = base.clone()
    assert set(lora.add_patches(patches, strength_patch=0.75)) == {"a.weight", "c.weight"}
    x = torch.randn(3, 512, device=device, dtype=torch.bfloat16)

    def step(packed, expected=None):
        comfy.model_prefetch.pin_modules(members, device, x.dtype)
        try:
            assert (model.combined._v_weight is not None) == packed
            out = model(x)
            if packed:
                # Combined members give up their own weights; the combined weight and c pack.
                assert model.a._v_weight is None and model.b._v_weight is None
                assert model.combined._v_weight.params.mma_packed and model.c._v_weight.params.mma_packed
                if expected:
                    # Un-rotation on dequantize is a batched matmul whose rounding depends on the row count.
                    torch.testing.assert_close(model.combined._v_weight.dequantize(), torch.cat(expected[:2]))
                    torch.testing.assert_close(model.c._v_weight.dequantize(), expected[2])
            else:
                assert not any(s._v_weight.params.mma_packed for s in members)
            return out.clone()
        finally:
            comfy.model_prefetch.cleanup_prefetched_modules(model, members)

    def check(split, packed):
        # The packed GEMM shares the int8 grid and int32 accumulation; only the fp32 epilogue order differs.
        torch.testing.assert_close(packed.float(), split.float(), atol=2e-2, rtol=1e-2)

    try:
        # An unprefetched forward runs the canonical layout; the first pin after a
        # load misses, resolves, packs and combines in the same pin.
        base.partially_load(device)
        split = model(x).clone()
        packed = [step(True, canonical), step(True, canonical)]
        assert torch.equal(packed[0], packed[1])
        check(split, packed[0])

        # The baked patch is what gets packed and combined. A reload dirties the members but
        # not the group; the pin that precedes every block forward drops the stale group on
        # the members' miss, so the unprefetched canonical reference drops it here.
        lora.partially_load(device)
        model.combined._v_weight = None
        patched = [model(x).clone(), step(True)]
        assert not torch.equal(split, patched[0])
        check(*patched)

        base.partially_load(device)
        assert torch.equal(packed[0], step(True, canonical))
    finally:
        torch.cuda.synchronize()
        base.unpatch_model(unpatch_weights=True)


def test_rms_norm_scale_adds_one_without_caching():
    norm = _norm(True)
    assert torch.equal(norm.scale(), norm.weight + 1.0)
    norm.weight.data.add_(1.0)
    assert torch.equal(norm.scale(), norm.weight + 1.0)
    plain = _norm(False)
    assert plain.scale() is plain.weight


@pytest.mark.parametrize("bits", [4, 6, 8, "fp8", "transposed"])
@pytest.mark.parametrize("activation", ["rms_norm", "swiglu"])
def test_input_activation_preserves_linear_and_patched_forward(bits, activation):
    from comfy.quant_ops import QuantizedTensor

    torch.manual_seed(7)
    w = torch.randn(32, 256, dtype=torch.bfloat16)
    if bits in (4, 6):
        weight = QuantizedTensor.from_float(w, "AsymW4A8Int8Layout", bits=bits)
    elif bits == "fp8":
        weight = QuantizedTensor.from_float(w, "TensorCoreFP8Layout")
    elif bits == "transposed":
        weight = QuantizedTensor.from_float(w.t().contiguous(), "TensorWiseINT8Layout").t()
    else:
        weight = QuantizedTensor.from_float(w, "TensorWiseINT8Layout")
    x = torch.randn(3, 512 if activation == "swiglu" else 256, dtype=torch.bfloat16)
    norm_weight = torch.randn(256, dtype=torch.bfloat16)
    bias = torch.randn(32, dtype=torch.bfloat16)
    residual = torch.randn(3, 32, dtype=torch.bfloat16)
    scale = torch.linspace(-1, 2, 32, dtype=torch.bfloat16)
    if activation == "rms_norm":
        activated = torch.nn.functional.rms_norm(x, (256,), norm_weight, 1e-6)
    else:
        gate, up = x.chunk(2, dim=-1)
        activated = torch.nn.functional.silu(gate) * up
    linear = torch.nn.functional.linear(activated, weight, bias)
    expected = torch.addcmul(residual, linear, scale)
    got = comfy.ops.linear_input_act_(x, weight, bias, activation, norm_weight, 1e-6, residual, scale)
    assert torch.equal(got, expected)

    layer = comfy.ops.manual_cast.Linear(256, 32, dtype=torch.bfloat16)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.bias = torch.nn.Parameter(bias, requires_grad=False)
    got = comfy.ops.linear_input_act(layer, x, activation, norm_weight, 1e-6, residual, scale)
    assert torch.equal(got, expected)

    if bits in ("fp8", "transposed"):
        layer = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16).Linear(256, 32)
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        layer.bias = torch.nn.Parameter(bias, requires_grad=False)
        layer.layout_type = weight._layout_cls
        layer.quant_format = "float8_e4m3fn" if bits == "fp8" else "int8_tensorwise"
        layer.pre_quant_scale = torch.linspace(0.25, 1.75, 256, dtype=torch.bfloat16)
        layer.input_scale = torch.tensor(0.01)
        expected = torch.addcmul(residual, layer(activated), scale)
        got = comfy.ops.linear_input_act(layer, x, activation, norm_weight, 1e-6, residual, scale)
        assert torch.equal(got, expected)

    class Patched(torch.nn.Module):
        comfy_force_forward = True

        def __init__(self):
            super().__init__()
            self.weight = weight

        def forward(self, value):
            return torch.nn.functional.linear(value, self.weight, bias) + 7

    got = comfy.ops.linear_input_act(Patched(), x, activation, norm_weight, 1e-6, residual, scale)
    assert torch.equal(got, torch.addcmul(residual, linear + 7, scale))


def _fake_kitchen(monkeypatch):
    import comfy.text_encoders.llama as llama
    calls = []

    def flash_gqa(q, k, v, kv_lengths, **kwargs):
        calls.append((q.shape, kv_lengths.clone(), kwargs))
        return torch.zeros(q.shape[0], q.shape[2], q.shape[1] * q.shape[3], dtype=q.dtype)
    monkeypatch.setattr(llama.comfy_kitchen, "flash_attention_decode_gqa", flash_gqa)
    return calls


def _gated_attention():
    from comfy.text_encoders.qwen35 import GatedAttention, Qwen35Config
    config = Qwen35Config(hidden_size=32, num_attention_heads=2, num_key_value_heads=1, head_dim=256)
    attn = GatedAttention(config, dtype=torch.bfloat16, ops=comfy.ops.manual_cast)
    for p in attn.parameters():
        p.data = torch.randn_like(p) * 0.1
    return attn


def test_int8_cache_requires_cli_flag_and_native_support(monkeypatch):
    import comfy.text_encoders.qwen35 as qwen35
    from comfy.text_encoders.llama import FixedKVCache
    attn = _gated_attention()
    device = torch.device("cpu")
    monkeypatch.setattr(qwen35, "int8_decode_is_available", lambda device: True)
    monkeypatch.setattr(cli_args, "use_ck_attention", True)
    monkeypatch.setenv("COMFY_INT8_KV", "0")
    assert attn.kv_cache_type(device, torch.bfloat16) is qwen35.Int8FixedKVCache
    for dtype, head_dim in ((torch.float16, 256), (torch.float32, 256), (torch.bfloat16, 128)):
        attn.head_dim = head_dim
        assert attn.kv_cache_type(device, dtype) is FixedKVCache
    attn.head_dim = 256
    monkeypatch.setattr(qwen35, "int8_decode_is_available", lambda device: False)
    assert attn.kv_cache_type(device, torch.bfloat16) is FixedKVCache
    monkeypatch.setattr(qwen35, "int8_decode_is_available", lambda device: True)
    monkeypatch.setattr(cli_args, "use_ck_attention", False)
    monkeypatch.setenv("COMFY_INT8_KV", "1")
    assert attn.kv_cache_type(device, torch.bfloat16) is FixedKVCache
    for dtype, head_dim in ((torch.float16, 256), (torch.float32, 256), (torch.bfloat16, 128)):
        attn.head_dim = head_dim
        assert attn.kv_cache_type(device, dtype) is FixedKVCache


def test_cache_masks_with_device_length(monkeypatch):
    from comfy.text_encoders.llama import FixedKVCache
    calls = _fake_kitchen(monkeypatch)
    shared = FixedKVCache.shared(1, "cpu")
    kv = FixedKVCache.zeros(1, 2, 32, 256, "cpu", torch.bfloat16, shared)
    kv.index = 10
    kv.prepare(3)
    assert kv.position.tolist()[:3] == [10, 11, 12] and kv.seqlen.tolist() == [13]
    xq = torch.randn(1, 4, 3, 256, dtype=torch.bfloat16)
    xk = torch.randn(1, 2, 3, 256, dtype=torch.bfloat16)
    kv.write(xk, xk)
    out = kv.attend(xq, xk, xk)
    assert out.shape == (1, 3, 1024) and calls[-1][1].tolist() == [13]
    assert torch.equal(kv.key[:, :, 10:13], xk)


def _masked_attention(q, k, v, mask):
    groups = q.shape[1] // k.shape[1]
    scores = q.float() @ k.float().repeat_interleave(groups, 1).transpose(-1, -2) * q.shape[-1] ** -0.5 + mask.float()
    out = scores.softmax(-1) @ v.float().repeat_interleave(groups, 1)
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


def test_cache_mask_matches_attend(monkeypatch):
    # the additive mask reproduces attend()'s chain staircase and tree ancestry over the whole cache
    from comfy.text_encoders.llama import FixedKVCache
    tree = _tree2s2()
    torch.manual_seed(0)
    shared = FixedKVCache.shared(2, "cpu")
    kv = FixedKVCache.zeros(2, 1, 24, 64, "cpu", torch.float32, shared)
    kv.key.normal_()
    kv.value.normal_()
    kv.index = 9
    for seq, shaped in ((1, None), (3, None), (8, tree)):
        kv.tracker["tree"] = shaped
        kv.prepare(seq)
        xq = torch.randn(2, 2, seq, 64)
        xk = torch.randn(2, 1, seq, 64)
        xv = torch.randn(2, 1, seq, 64)
        kv.write(xk, xv)
        expected = kv.attend(xq, xk, xv)
        mask = kv.mask(seq)
        assert mask.shape == (2, 1, seq, 24) and mask.dtype == torch.float32
        visible = (mask == 0)[0, 0]
        if shaped is None:
            assert visible.sum(-1).tolist() == [10 + j for j in range(seq)]
        else:
            assert visible[:, 9:17].int().tolist() == [[(m >> t) & 1 for t in range(8)] for m in tree.mask.tolist()]
            assert visible[:, :9].all() and not visible[:, 17:].any()
        torch.testing.assert_close(_masked_attention(xq, kv.key, kv.value, mask), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prepared_cache_masks_share_buffers_and_refresh_after_restore(batch, dtype):
    from comfy.text_encoders.llama import FixedKVCache
    shared = FixedKVCache.shared(batch, "cpu")
    caches = [FixedKVCache.zeros(batch, 1, 32, 64, "meta", dtype, shared) for _ in range(2)]
    first, second = caches
    for cache in caches:
        cache.index = 9
        cache.prepare(3)
        cache.prepare_mask(3, dtype)
    mask = first.get_mask(3, dtype)
    assert mask is second.get_mask(3, dtype)
    assert torch.equal(mask, first.mask(3))
    assert first.can_write_in_place(23)
    assert not first.can_write_in_place(24)
    pointer = mask.data_ptr()
    step = first.tracker["mask_step"]
    second.prepare(3)
    second.prepare_mask(3, dtype)
    assert second.tracker["mask_step"] is step

    # Even restoring the same index must invalidate prepared derived state.
    mask.fill_(123)
    first.restore_state({"index": 9})
    first.prepare(3)
    first.prepare_mask(3, dtype)
    assert first.get_mask(3, dtype).data_ptr() == pointer
    assert torch.equal(mask, first.mask(3))

    first.advance(3)
    first.rollback(2)
    first.prepare(3)
    first.prepare_mask(3, dtype)
    assert first.get_mask(3, dtype).data_ptr() == pointer
    assert torch.equal(mask, first.mask(3))
    assert (mask == 0)[0, 0].sum(-1).tolist() == [11, 12, 13]


def test_deferred_ctl_rows_wait_for_their_previous_copy(monkeypatch):
    from comfy.text_encoders.qwen35 import LinearKV
    log = []

    class Event:
        def __init__(self, i):
            self.i = i

        def synchronize(self):
            log.append(("sync", self.i))

        def record(self, stream=None):
            log.append(("record", self.i))

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    tracker = LinearKV.deferred_tracker("cpu")
    tracker["copied"] = [Event(0), Event(1)]
    ctl = tracker["ctl"]
    assert ctl.shape == (comfy_kitchen.gated_delta_ctl_ints,)
    layers = [LinearKV(torch.zeros(1), torch.zeros(1), 0, None, None, ctl=ctl, ctl_tracker=tracker) for _ in range(2)]

    def step(n, discard=0):
        for kv in layers:
            kv.prepare(n)
        for kv in layers:
            kv.advance(n)
            if discard:
                kv.rollback(discard)
        return ctl[:2].tolist()

    assert step(10) == [0, 1]  # prefill commits directly
    assert step(3, discard=2) == [0, 0]
    assert [kv.uncommitted for kv in layers] == [1, 1] and layers[0].index == 11
    log.clear()
    assert step(3) == [1, 1]
    assert log == [("sync", 1), ("record", 1)]  # one copy per step, after its row's previous copy
    assert step(1) == [3, 0]


def _tree2s2():
    from comfy.text_encoders.qwen35 import MTP_MODES, VerifyTree
    capacity, spec = MTP_MODES["tree2s2"]
    return VerifyTree(spec, capacity, "cpu")


def test_verify_tree_shapes():
    from comfy.text_encoders.qwen35 import MTP_MODES, VerifyTree
    slots = comfy_kitchen.gated_delta_slot_max
    tree = _tree2s2()
    assert (tree.rows, tree.chain, tree.fanout) == (8, 2, 3)
    assert tree.parent == [-1, 0, 1, 1, 1, 0, 0, -1] and tree.depth == [0, 1, 2, 2, 2, 1, 1, 0]
    assert tree.mask.tolist() == [1, 3, 7, 11, 19, 33, 65, 128]
    assert tree.ctl[:slots].tolist() == tree.parent + [-1] * (slots - tree.rows)
    assert tree.ctl[slots:].tolist() == [32, 5, 6, 33, 3, 4, 2, 7] + list(range(tree.rows, slots))
    tree = VerifyTree(MTP_MODES["tree4s1m8"][1], 8, "cpu")
    assert (tree.rows, tree.chain, tree.fanout) == (8, 4, 2)
    assert tree.parent == [-1, 0, 1, 2, 3, 2, 1, 0] and tree.depth == [0, 1, 2, 3, 4, 3, 2, 1]
    assert tree.mask.tolist() == [1, 3, 7, 15, 31, 39, 67, 129]
    assert tree.ctl[:slots].tolist() == tree.parent + [-1] * (slots - tree.rows)
    assert tree.ctl[slots:].tolist() == [32, 7, 33, 6, 34, 5, 35, 4] + list(range(tree.rows, slots))
    mask_ptr, pos_ptr = tree.mask.data_ptr(), tree.positions.data_ptr()
    tree.update([[[[[[[[]]]]]]]])
    assert tree.mask.tolist() == [1, 3, 7, 15, 31, 63, 127, 255]
    assert tree.positions.tolist() == [list(range(8))]
    tree.update(MTP_MODES["tree4s1m8"][1])
    assert tree.mask.data_ptr() == mask_ptr and tree.positions.data_ptr() == pos_ptr
    assert tree.mask.tolist() == [1, 3, 7, 15, 31, 39, 67, 129]
    assert tree.positions.tolist() == [[0, 1, 2, 3, 4, 3, 2, 1]]
    for name, depth in (("tree2s1", 2), ("tree3s1", 3)):
        tree = VerifyTree(MTP_MODES[name][1], MTP_MODES[name][0], "cpu")
        assert (tree.rows, tree.chain, tree.fanout) == (8, depth, 2)
    chain = VerifyTree(MTP_MODES["3"][1], 4, "cpu")
    assert (chain.rows, chain.chain, chain.fanout, chain.children[:3]) == (4, 3, 1, [[1], [2], [3]])
    assert chain.mask.tolist() == [1, 3, 7, 15]
    for depth, capacity in ((2, 4), (4, 8), (5, 8)):
        tree = VerifyTree(MTP_MODES[str(depth)][1], capacity, "cpu")
        assert tree.chain == depth and tree.rows == capacity
        assert tree.parent[depth + 1:] == [-1] * (capacity - depth - 1)
        assert tree.ctl[slots + depth + 1:].tolist() == list(range(depth + 1, slots))
        assert all(not children for children in tree.children[depth:])


def test_tree_verify_cache_prefix_and_commit_path():
    from comfy.text_encoders.llama import FixedKVCache
    tree = _tree2s2()
    shared = FixedKVCache.shared(1, "cpu")
    kv = FixedKVCache.zeros(1, 1, 32, 256, "cpu", torch.bfloat16, shared)
    kv.index = 10
    kv.tracker["tree"] = tree
    kv.prepare(8)
    assert kv.seqlen.tolist() == [10]
    kv.tracker["tree"] = None
    kv.prepare(8)
    assert kv.seqlen.tolist() == [18]
    for r in range(7):
        kv.key[:, :, 10 + r] = r
        kv.value[:, :, 10 + r] = -r
    kv.commit_path(10, [0, 1, 4])
    assert kv.key[0, 0, 10:13, 0].tolist() == [0, 1, 4] and kv.value[0, 0, 12, 0].item() == -4


def test_deferred_ctl_carries_accepted_path_and_tree_program():
    from comfy.text_encoders.qwen35 import LinearKV
    slots = comfy_kitchen.gated_delta_slot_max
    tree = _tree2s2()
    tracker = LinearKV.deferred_tracker("cpu")
    tracker["tree"] = tree
    ctl = tracker["ctl"]
    kv = LinearKV(torch.zeros(1), torch.zeros(1), 5, None, None, ctl=ctl, ctl_tracker=tracker)
    kv.prepare(8)
    assert ctl[2:2 + slots].tolist() == list(range(slots))
    assert torch.equal(ctl[2 + slots:], tree.ctl)
    kv.advance(8)
    kv.rollback(5)
    kv.commit_path(5, [0, 1, 4])
    kv.prepare(8)
    assert ctl[0].item() == 3
    assert ctl[2:2 + slots].tolist() == [0, 1, 4] + list(range(3, slots))
    tracker["tree"] = None
    kv.advance(8)
    kv.prepare(1)
    assert ctl[2:].tolist() == tracker["single"].tolist()


def _tiny_model(monkeypatch, layers=4, head_dim=64):
    import comfy.text_encoders.qwen35 as qwen35
    monkeypatch.setitem(qwen35.QWEN35_MODELS, "tiny", dict(vision=dict(hidden_size=32, num_heads=2, intermediate_size=64, depth=1)))

    class Tiny(qwen35.Qwen35):
        model_type = "tiny"
    config = dict(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, layer_types=qwen35._qwen35_layer_types(layers),
                  num_attention_heads=2, num_key_value_heads=1, head_dim=head_dim, linear_num_key_heads=2, linear_num_value_heads=2,
                  linear_key_head_dim=16, linear_value_head_dim=16, mtp=True, lm_head=True, stop_tokens=[])
    torch.manual_seed(0)
    model = Tiny(config, torch.float32, "cpu", comfy.ops.manual_cast)
    model.requires_grad_(False)
    for name, p in model.named_parameters():
        p.data = torch.randn_like(p) * (0.05 if "norm" in name else 0.3)
    model.model.lm_head.weight.data[:8] *= 4  # a few likely tokens, so some drafts survive

    # Generation loads its KV cache into a model state, as CLIP.generate does; each test ends its node.
    monkeypatch.setattr(comfy.model_management, "EPHEMERAL_MODELS", [])
    generate = model.generate

    def generate_with_cache(*args, model_state=None, **kwargs):
        if model_state is None:
            model_state = comfy.model_state.ModelState()
        comfy.model_management.register_ephemeral_model(model_state)
        return generate(*args, model_state=model_state, **kwargs)
    model.generate = generate_with_cache
    return model


@pytest.mark.parametrize("image_prompt", [False, True])
def test_greedy_mtp_matches_plain_greedy(monkeypatch, image_prompt):
    # chain and tree verify through the kitchen torch paths: GQA prefix + tree merge, deferred DeltaNet
    from comfy.text_encoders.llama import FixedKVCache
    from comfy.text_encoders.qwen_vl import qwen2vl_mrope_position_ids
    model = _tiny_model(monkeypatch)
    discards = []
    rollback = FixedKVCache.rollback
    monkeypatch.setattr(FixedKVCache, "rollback", lambda self, discard=1: discards.append(discard) or rollback(self, discard))
    embeds = torch.randn(1, 24 if image_prompt else 5, 64)
    image_info = [{"type": "image", "index": 3, "size": 16, "extra": torch.tensor([[1, 8, 8]])}] if image_prompt else []
    positions = qwen2vl_mrope_position_ids(image_info, embeds.shape[1], "cpu")
    if image_prompt:
        assert positions.shape == (3, 24) and positions[:, -1].tolist() == [11, 11, 11]
    plain = model.generate(embeds.clone(), do_sample=False, max_length=40, mtp=False, position_ids=positions)
    for mtp in (True, "2", "3", "4", "5", "tree2s1", "tree2s2", "tree3s1", "tree4s1m8"):
        discards.clear()
        prefixes = []
        with stream_generated_tokens(lambda ids: prefixes.append(ids.copy())):
            assert model.generate(embeds.clone(), do_sample=False, max_length=40, mtp=mtp, position_ids=positions) == plain
        assert prefixes[0] == plain[:1] and prefixes[-1] == plain
        assert all(ids == plain[:len(ids)] for ids in prefixes)
        assert discards and min(discards) < max(discards)  # partial acceptance happened


@pytest.mark.parametrize("quantile", [0.42, 0.8, 0.92])
@pytest.mark.parametrize("top_k", [0, 7])
def test_sampled_tree_matches_sequential_with_same_draws(monkeypatch, quantile, top_k):
    # Couple draws by quantile rather than RNG consumption: unused tree rows also sample.
    def draw(weights, num_samples, generator=None):
        assert num_samples == 1
        cdf = weights.cumsum(-1) / weights.sum(-1, keepdim=True)
        return (cdf < quantile).sum(-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", draw)
    model = _tiny_model(monkeypatch)
    embeds = torch.randn(1, 5, 64)
    settings = dict(do_sample=True, max_length=65, temperature=0.7, top_k=top_k, top_p=0.95,
                    min_p=0.05, repetition_penalty=1.2, presence_penalty=0.8)
    expected = model.generate(embeds.clone(), mtp=False, **settings)
    for preset in (True, "2", "3", "4", "5", "tree2s1", "tree2s2", "tree3s1", "tree4s1m8"):
        assert model.generate(embeds.clone(), mtp=preset, **settings) == expected, preset
        stop = expected[4]
        stopped = expected[:expected.index(stop) + 1]
        assert model.generate(embeds.clone(), mtp=preset, stop_tokens=[stop], **settings) == stopped


@pytest.mark.parametrize("sampled", [False, True])
def test_adaptive_switch_preserves_sequential_output(monkeypatch, sampled):
    import comfy.text_encoders.qwen35 as qwen35

    def draw(weights, num_samples, generator=None):
        cdf = weights.cumsum(-1) / weights.sum(-1, keepdim=True)
        return (cdf < 0.8).sum(-1, keepdim=True)

    switches = []

    def best_widths(widths, hits, draft_ms, verify_ms):
        # every 32nd step: cycle through shapes that differ in depth and fanout
        assert len(hits) == 7 and all(h >= 0 for row in hits for h in row)
        switches.append(((1,) * 7, (2, 1, 4), (7,), (4, 3))[len(switches) % 4])
        return switches[-1]

    monkeypatch.setattr(torch, "multinomial", draw)
    monkeypatch.setattr(qwen35, "best_widths", best_widths)
    model = _tiny_model(monkeypatch)
    embeds = torch.randn(1, 5, 64)
    settings = dict(do_sample=sampled, max_length=400, temperature=0.7, top_k=7,
                    top_p=0.95, min_p=0.05, repetition_penalty=1.2, presence_penalty=0.8)
    expected = model.generate(embeds.clone(), mtp=False, **settings)
    assert model.generate(embeds.clone(), mtp=True, **settings) == expected
    assert len(set(switches)) == 4, switches
    assert model.generate(embeds.clone(), mtp=False, **{**settings, "repetition_penalty": 1.0, "presence_penalty": 0.0}) != expected


def _continue(model, state, ids, **kwargs):
    """The next turn as TextGenerate runs it: Qwen35ClipModel.generate feeds the saved pending tokens before `ids`."""
    from comfy.text_encoders.qwen35 import Qwen35ClipModel
    device = next(model.parameters()).device
    clip = types.SimpleNamespace(model_state=state, execution_device=device, transformer=model,
                                 process_tokens=lambda tokens, device: (model.model.embed_tokens(torch.tensor(tokens, device=device)), None, None, []))
    settings = dict(do_sample=False, max_length=12, temperature=1.0, top_k=50, top_p=0.9, min_p=0.0, repetition_penalty=1.0, seed=0, mtp="3")
    return Qwen35ClipModel.generate(clip, [[(t,) for t in ids]], **{**settings, **kwargs})


def _resume(model, path, ids, **kwargs):
    # the next turn reopens the saved file, as a later prompt would
    saved = comfy.model_state.ModelState.open(path, create="never")
    try:
        return _continue(model, saved, ids, **kwargs)
    finally:
        saved.release()


def _embed(model, *turns):
    return model.model.embed_tokens(torch.tensor([sum(turns, [])], device=next(model.parameters()).device))


def _ids(n):
    return torch.randint(0, 97, (n,)).tolist()


@pytest.mark.parametrize("mtp", [False, "3", "tree2s2"])
@pytest.mark.parametrize("penalized", [False, True])
def test_continuation_from_model_state_matches_uninterrupted_generation(monkeypatch, tmp_path, mtp, penalized):
    model = _tiny_model(monkeypatch)
    embeds = torch.randn(1, 5, 64)
    penalties = dict(repetition_penalty=1.2, presence_penalty=0.8) if penalized else {}
    expected = model.generate(embeds.clone(), do_sample=False, max_length=20, mtp=False, **penalties)
    for cutoff in (2, 4, 7, 9):
        path = str(tmp_path / f"{cutoff}.safetensors")
        state = comfy.model_state.ModelState.open(path)
        first = model.generate(embeds.clone(), do_sample=False, max_length=cutoff, mtp=mtp, model_state=state, **penalties)
        # the last decode step's rows are saved as pending tokens, so the DeltaNet state holds none uncommitted
        pending = state.metadata["pending"]
        assert 1 < len(pending) <= 9 and pending == first[-len(pending):]
        assert state.metadata["length"] == state.metadata["position"] == embeds.shape[1] + cutoff - len(pending)
        assert all(c["uncommitted"] == 0 for c in state.metadata["caches"] if "uncommitted" in c)
        state.flush()
        state.save(path)
        rest = _resume(model, path, [], max_length=20 - cutoff, mtp=mtp, **penalties)
        assert first + rest == expected


def _prefill_spy(monkeypatch, model):
    # the rows of each prefill forward, and the last hidden state each generate's first logits read
    from comfy.text_encoders.llama import BaseGenerate
    rows, hidden = [], []
    prefill = BaseGenerate.prefill
    monkeypatch.setattr(BaseGenerate, "prefill", lambda self, embeds, *a, **kw: rows.append(embeds.shape[1]) or prefill(self, embeds, *a, **kw))
    logits = model.logits
    model.logits = lambda x: hidden.append(x[:, -1].clone()) or logits(x)
    return rows, hidden


def _two_turns(model, tmp_path, new, mtp, rows, hidden):
    """A 5-token first turn saved to a file, then a resumed second turn of `new` tokens and the same turn from a
    single-pass prefill: (resumed ids, single-pass ids, resumed hidden, single-pass hidden, pending tokens, the
    resumed turn's prefill rows)."""
    embeds, turn = torch.randn(1, 5, 64), _ids(new)
    path = str(tmp_path / "state.safetensors")
    state = comfy.model_state.ModelState.open(path)
    first = model.generate(embeds.clone(), do_sample=False, max_length=6, mtp=mtp, model_state=state)
    pending = state.metadata["pending"]
    state.flush()
    state.save(path)
    rows.clear(), hidden.clear()
    resumed = _resume(model, path, turn, mtp=mtp)
    resumed_hidden = hidden[0]
    resumed_rows = list(rows)
    hidden.clear()
    expected = model.generate(torch.cat([embeds, _embed(model, first, turn)], dim=1), do_sample=False, max_length=12, mtp=mtp)
    return resumed, expected, resumed_hidden, hidden[0], pending, resumed_rows


@pytest.mark.parametrize("mtp", [False, "3", True])
@pytest.mark.parametrize("new", [3, 30, 4200])
def test_resumed_turn_matches_a_single_pass_prefill(monkeypatch, tmp_path, mtp, new):
    # 3 new tokens take the decode rows, 30 one batched forward, 4200 three equal batched forwards that also
    # outgrow the saved 4096-token capacity
    model = _tiny_model(monkeypatch)
    rows, hidden = _prefill_spy(monkeypatch, model)
    resumed, expected, resumed_hidden, expected_hidden, pending, resumed_rows = _two_turns(model, tmp_path, new, mtp, rows, hidden)
    total = len(pending) + new
    if total > 2048:
        assert len(resumed_rows) == 3 and sum(resumed_rows) == total and max(resumed_rows) - min(resumed_rows) <= 1
    elif total > 8:
        assert resumed_rows == [total]
    else:
        assert max(resumed_rows) <= 8 and sum(resumed_rows) == len(pending) + new
    assert resumed == expected
    torch.testing.assert_close(resumed_hidden, expected_hidden, atol=1e-4, rtol=1e-4)


def test_a_resident_state_grows_then_keeps_its_capacity(monkeypatch):
    # a direct caller continues the same state object, still resident, past its first capacity; the turn after that
    # fits the grown cache and keeps it
    model = _tiny_model(monkeypatch)
    _, hidden = _prefill_spy(monkeypatch, model)
    embeds, long, short = torch.randn(1, 5, 64), _ids(4200), _ids(30)
    state = comfy.model_state.ModelState()
    first = model.generate(embeds.clone(), do_sample=False, max_length=6, mtp="3", model_state=state)
    assert state.tensors is None and state.metadata["capacity"] == 4096
    second = _continue(model, state, long)
    assert state.metadata["capacity"] == 8192
    hidden.clear()
    third = _continue(model, state, short)
    resumed_hidden = hidden[0]
    assert state.metadata["capacity"] == 8192
    state.release()
    hidden.clear()
    full = torch.cat([embeds, _embed(model, first, long, second, short)], dim=1)
    assert third == model.generate(full, do_sample=False, max_length=12, mtp="3")
    torch.testing.assert_close(resumed_hidden, hidden[0], atol=1e-4, rtol=1e-4)


def test_a_turn_that_fits_keeps_the_saved_capacity(monkeypatch):
    # an earlier turn's max_length can leave a state more room than the next turn needs; its cache keeps that size
    model = _tiny_model(monkeypatch)
    state = comfy.model_state.ModelState(metadata={"capacity": 8192})
    model.generate(torch.randn(1, 5, 64), do_sample=False, max_length=6, mtp="3", model_state=state)
    _continue(model, state, _ids(30))
    state.flush()
    assert state.metadata["capacity"] == 8192 and state.tensors["layers.3.key.weight"].shape[2] == 8192
    state.release()


def test_an_int8_turn_that_grows_matches_one_that_started_with_room(monkeypatch):
    from comfy.text_encoders.qwen35 import int8_decode_is_available
    device = torch.device("cuda:0")
    if not (torch.cuda.is_available() and int8_decode_is_available(device)):
        pytest.skip("INT8 decode needs CUDA comfy-kitchen")
    model = _tiny_model(monkeypatch, head_dim=256).to(device)
    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.comfy_attention.method = "comfy_kitchen_int8"
    _, hidden = _prefill_spy(monkeypatch, model)
    embeds, turn = torch.randn(1, 5, 64, device=device), _ids(4200)
    runs = []
    for start in (None, 8192):
        state = comfy.model_state.ModelState(metadata={} if start is None else {"capacity": start})
        first = model.generate(embeds.clone(), do_sample=False, max_length=6, mtp="3", model_state=state)
        state.flush()
        capacity = state.metadata["capacity"]
        hidden.clear()
        second = _continue(model, state, turn)
        state.flush()
        assert (capacity, state.metadata["capacity"]) == (start or 4096, 8192)
        assert any(".packed_" in name for name in state.tensors)
        runs.append((first, second, hidden[0].float().cpu()))
        state.release()
    assert runs[0][:2] == runs[1][:2]
    torch.testing.assert_close(runs[0][2], runs[1][2], atol=1e-5, rtol=1e-5)


def test_a_rewound_int8_turn_matches_a_single_pass_prefill(monkeypatch):
    # the save rolls the INT8 attention cache back with the DeltaNet state, so the resumed turn lines up with one pass
    from comfy.text_encoders.qwen35 import int8_decode_is_available
    device = torch.device("cuda:0")
    if not (torch.cuda.is_available() and int8_decode_is_available(device)):
        pytest.skip("INT8 decode needs CUDA comfy-kitchen")
    model = _tiny_model(monkeypatch, head_dim=256).to(device)
    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            layer.self_attn.comfy_attention.method = "comfy_kitchen_int8"
    _, hidden = _prefill_spy(monkeypatch, model)
    embeds, turn = torch.randn(1, 5, 64, device=device), _ids(30)
    state = comfy.model_state.ModelState()
    first = model.generate(embeds.clone(), do_sample=False, max_length=6, mtp="3", model_state=state)
    assert len(state.metadata["pending"]) > 1
    layers = len(model.model.layers)
    assert [c["index"] for c in state.metadata["caches"][:layers]] == [state.metadata["length"]] * layers
    hidden.clear()
    _continue(model, state, turn)
    resumed_hidden = hidden[0]
    state.release()
    hidden.clear()
    model.generate(torch.cat([embeds, _embed(model, first, turn)], dim=1), do_sample=False, max_length=12, mtp="3")
    torch.testing.assert_close(resumed_hidden.float(), hidden[0].float(), atol=0.05, rtol=0.02)


def test_a_batched_resume_on_cuda_matches_a_single_pass_prefill(monkeypatch):
    # bf16 with the device's attention: the rectangular causal mask and the DeltaNet state continued from a saved one
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    device = torch.device("cuda:0")
    model = _tiny_model(monkeypatch).to(device, torch.bfloat16)
    rows, hidden = _prefill_spy(monkeypatch, model)
    embeds, turn = torch.randn(1, 5, 64, device=device, dtype=torch.bfloat16), _ids(30)
    state = comfy.model_state.ModelState()
    first = model.generate(embeds.clone(), do_sample=False, max_length=6, mtp=False, model_state=state)
    pending = state.metadata["pending"]
    rows.clear(), hidden.clear()
    _continue(model, state, turn, mtp=False)
    resumed_hidden = hidden[0]
    assert rows[0] == len(pending) + len(turn)
    state.release()
    hidden.clear()
    # hidden states only: greedy ids can flip at a bf16 near-tie on another GPU
    model.generate(torch.cat([embeds, _embed(model, first, turn)], dim=1), do_sample=False, max_length=12, mtp=False)
    torch.testing.assert_close(resumed_hidden.float(), hidden[0].float(), atol=0.05, rtol=0.02)


def test_a_state_saved_with_uncommitted_rows_resumes_through_the_decode_rows(monkeypatch, tmp_path):
    # files saved before the rewind still hold the last step's rows in the DeltaNet side buffers
    from comfy.text_encoders.llama import BaseGenerate
    from comfy.text_encoders.qwen35 import Qwen35
    model = _tiny_model(monkeypatch)
    rows, hidden = _prefill_spy(monkeypatch, model)
    rewind = Qwen35.save_generation_state
    saves = []

    def save(self, state, *args):
        BaseGenerate.save_generation_state(self, state, *args)
        saves.append([c.get("uncommitted", 0) for c in state["caches"]])
        Qwen35.save_generation_state = rewind  # only the first turn's state is saved the old way
    monkeypatch.setattr(Qwen35, "save_generation_state", save)
    resumed, expected, resumed_hidden, expected_hidden, pending, resumed_rows = _two_turns(model, tmp_path, 30, "3", rows, hidden)
    assert len(pending) == 1 and max(saves[0]) > 0
    assert max(resumed_rows) <= 8 and sum(resumed_rows) == 31
    assert resumed == expected
    torch.testing.assert_close(resumed_hidden, expected_hidden, atol=1e-4, rtol=1e-4)


def test_a_rewound_state_also_resumes_through_the_decode_rows(monkeypatch, tmp_path):
    # master resumes every state through the decode rows; route this one there, as an INT8 cache would be
    import comfy.text_encoders.qwen35 as qwen35
    from comfy.text_encoders.llama import FixedKVCache
    model = _tiny_model(monkeypatch)
    rows, hidden = _prefill_spy(monkeypatch, model)
    monkeypatch.setattr(qwen35, "Int8FixedKVCache", FixedKVCache)
    resumed, expected, resumed_hidden, expected_hidden, pending, resumed_rows = _two_turns(model, tmp_path, 30, "3", rows, hidden)
    assert len(pending) > 1 and max(resumed_rows) <= 8 and sum(resumed_rows) == len(pending) + 30
    assert resumed == expected
    torch.testing.assert_close(resumed_hidden, expected_hidden, atol=1e-4, rtol=1e-4)


def test_a_turn_that_stops_at_once_after_decode_rows_is_saved_as_it_is(monkeypatch):
    # its uncommitted rows are prompt tokens that no generated token follows, so they can't be handed back as pending
    model = _tiny_model(monkeypatch)
    rows, hidden = _prefill_spy(monkeypatch, model)
    embeds, short, turn = torch.randn(1, 5, 64), _ids(3), _ids(30)
    state = comfy.model_state.ModelState()
    first = model.generate(embeds.clone(), do_sample=False, max_length=6, mtp="3", model_state=state)
    second = _continue(model, state, short, max_length=1)
    assert state.metadata["pending"] == second and any(c.get("uncommitted") for c in state.metadata["caches"])
    rows.clear(), hidden.clear()
    third = _continue(model, state, turn)
    resumed_hidden = hidden[0]
    assert max(rows) <= 8
    state.release()
    hidden.clear()
    full = torch.cat([embeds, _embed(model, first, short, second, turn)], dim=1)
    assert third == model.generate(full, do_sample=False, max_length=12, mtp="3")
    torch.testing.assert_close(resumed_hidden, hidden[0], atol=1e-4, rtol=1e-4)


def test_an_int8_attention_cache_resumes_through_the_decode_rows(monkeypatch, tmp_path):
    import comfy.text_encoders.llama as llama
    from comfy.text_encoders.qwen35 import GatedAttention
    model = _tiny_model(monkeypatch, head_dim=256)
    monkeypatch.setattr(llama, "Int8DecodeCache", _FakePacked, raising=False)
    monkeypatch.setattr(GatedAttention, "kv_cache_type", lambda self, device, dtype: llama.Int8FixedKVCache)
    rows, hidden = _prefill_spy(monkeypatch, model)
    *_, pending, resumed_rows = _two_turns(model, tmp_path, 30, "3", rows, hidden)
    assert max(resumed_rows) <= 8 and sum(resumed_rows) == len(pending) + 30


class _FakePacked:
    # Int8DecodeCache boundary with 4-row pages: records the BF16 refreshes it is asked for
    def __init__(self, batch, heads, capacity, device):
        self.key = torch.zeros(batch, (capacity + 3) // 4, heads, 4, 256, dtype=torch.int8)
        self.value = torch.zeros(batch, (capacity + 3) // 4, heads, 256, 4, dtype=torch.int8)
        self.key_scale = torch.zeros(batch, (capacity + 3) // 4, heads, 4)
        self.value_scale = torch.zeros(batch, (capacity + 3) // 4, heads, 256)
        self.updates = []

    def update(self, key, value, length, initialize=False):
        self.updates.append((length.tolist(), initialize))

    def attend(self, query, length):
        batch, heads, seq, dim = query.shape
        return torch.zeros(batch, seq, heads * dim, dtype=query.dtype), torch.zeros(batch, heads, seq)


def _int8_cache(monkeypatch, capacity=32):
    import comfy.text_encoders.llama as llama
    from comfy.text_encoders.llama import FixedKVCache
    _fake_kitchen(monkeypatch)
    merges = []

    def tree_merge(out, lse, q, k, v, mask, result):
        merges.append((k, v, mask.clone()))
        return out
    monkeypatch.setattr(llama, "Int8DecodeCache", _FakePacked, raising=False)
    monkeypatch.setattr(llama.comfy_kitchen, "flash_attention_decode_tree_merge", tree_merge)
    shared = FixedKVCache.shared(1, "cpu")
    return llama.Int8FixedKVCache.zeros(1, 1, capacity, 256, "cpu", torch.bfloat16, shared), merges


def test_int8_cache_merges_current_chain_rows(monkeypatch):
    kv, merges = _int8_cache(monkeypatch)
    prefill = torch.randn(1, 1, 10, 256, dtype=torch.bfloat16)
    kv.prepare(10)
    kv.append(prefill, prefill)
    kv.advance(10)
    kv.prepare(3)
    xq = torch.randn(1, 2, 3, 256, dtype=torch.bfloat16)
    xk = torch.randn(1, 1, 3, 256, dtype=torch.bfloat16)
    xv = torch.randn(1, 1, 3, 256, dtype=torch.bfloat16)
    kv.write(xk, xv)
    assert kv.attend(xq, xk, xv).shape == (1, 3, 512)
    # the committed prefix is quantized once, then refreshed to the same length before attending
    assert kv.packed.updates == [([10], True), ([10], False)]
    k, v, mask = merges[-1]
    assert k is xk and v is xv and mask.tolist() == [1, 3, 7]


def test_int8_cache_keeps_bounded_circular_window(monkeypatch):
    for capacity in (3, 5, 11, 12, 13):
        kv, _ = _int8_cache(monkeypatch, capacity)
        assert kv.key.shape == (1, 1, min(capacity, 12), 256)
    kv, _ = _int8_cache(monkeypatch)
    # three 4-row pages of BF16 window for a 32-row capacity
    assert kv.key.shape == (1, 1, 12, 256)
    prefill = torch.randn(1, 1, 14, 256, dtype=torch.bfloat16)
    kv.prepare(14)
    out_k, _ = kv.append(prefill, prefill)
    assert out_k is prefill and kv.packed.updates == [([14], True)]
    # only the newest rows survive, absolute row i at slot i % 12
    assert torch.equal(kv.key[:, :, 2:12], prefill[:, :, 2:12])
    assert torch.equal(kv.key[:, :, :2], prefill[:, :, 12:14])
    kv.advance(14)
    kv.prepare(3)
    assert kv.position[:3].tolist() == [14, 15, 16]
    xk = torch.randn(1, 1, 3, 256, dtype=torch.bfloat16)
    kv.write(xk, xk)
    kv.attend(torch.randn(1, 2, 3, 256, dtype=torch.bfloat16), xk, xk)
    assert torch.equal(kv.key[:, :, 2:5], xk) and kv.packed.updates[-1] == ([14], False)


@pytest.mark.parametrize("path", [[0, 1, 2, 3, 4], [0, 1, 2, 5], [0, 7]])
def test_tree4s1m8_cache_commits_deep_and_sibling_paths(monkeypatch, path):
    from comfy.text_encoders.qwen35 import MTP_MODES, VerifyTree
    tree = VerifyTree(MTP_MODES["tree4s1m8"][1], 8, "cpu")
    kv, merges = _int8_cache(monkeypatch)
    kv.index = 10
    kv.tracker["tree"] = tree
    kv.prepare(8)
    xk = torch.randn(1, 1, 8, 256, dtype=torch.bfloat16)
    kv.write(xk, -xk)
    kv.attend(torch.randn(1, 2, 8, 256, dtype=torch.bfloat16), xk, -xk)
    assert merges[-1][2].tolist() == [1, 3, 7, 15, 31, 39, 67, 129]
    kv.advance(8)
    kv.rollback(8 - len(path))
    kv.commit_path(10, path)
    assert kv.index == 10 + len(path)
    for token, row in enumerate(path, 10):
        assert torch.equal(kv.key[:, :, token % 12], xk[:, :, row])
        assert torch.equal(kv.value[:, :, token % 12], -xk[:, :, row])


def _attention_config(config):
    return torch.tensor(list(json.dumps(config).encode()), dtype=torch.uint8)


def test_checkpoint_and_lora_attention_select_each_kv_layer(monkeypatch):
    import comfy.ldm.modules.attention as attention
    import comfy.lora
    import comfy.text_encoders.qwen35 as qwen35
    from comfy.text_encoders.llama import FixedKVCache

    monkeypatch.setattr(attention, "COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE", True)
    monkeypatch.setattr(qwen35.comfy_kitchen, "int8_attention_is_available", lambda device: True)
    monkeypatch.setattr(qwen35.comfy_kitchen, "sol_attn_is_available", lambda device: False)
    monkeypatch.setattr(qwen35, "int8_decode_is_available", lambda device: True)
    monkeypatch.setattr(cli_args, "use_ck_attention", False)
    model = _tiny_model(monkeypatch, layers=8, head_dim=256)
    key = "model.layers.3.self_attn.comfy_attention.config"
    mtp_key = "mtp.layers.0.self_attn.comfy_attention.config"
    encoded = _attention_config([{"attention": "comfy_kitchen_sol"}, {"attention": "comfy_kitchen_int8"}])
    sd = model.state_dict()
    sd[key] = sd[mtp_key] = encoded
    model.load_state_dict(sd, strict=True)
    assert torch.equal(model.state_dict()[key], encoded)
    device = torch.device("cpu")

    def cache_types():
        kv = model.init_kv_cache(1, 32, device, torch.bfloat16)
        draft = model.mtp.layers[0].self_attn.init_kv_cache(1, 32, device, torch.bfloat16, {})
        return type(kv.caches[3]), type(kv.caches[7]), type(draft)

    assert cache_types() == (qwen35.Int8FixedKVCache, FixedKVCache, qwen35.Int8FixedKVCache)
    monkeypatch.setattr(qwen35.comfy_kitchen, "sol_attn_is_available", lambda device: True)
    sol = _attention_config({"attention": "comfy_kitchen_sol", "tau": 0.75})
    patcher = ModelPatcher(model, device, device)
    patches = comfy.lora.load_lora({key: sol, mtp_key: sol}, {})
    assert set(patcher.add_patches(patches, strength_patch=0)) == {key, mtp_key}
    patcher.patch_model(load_weights=False)
    assert cache_types() == (qwen35.Int8FixedKVCache, FixedKVCache, qwen35.Int8FixedKVCache)
    patcher.unpatch_model(unpatch_weights=False)
    patcher.add_patches(patches)
    patcher.patch_model(load_weights=False)
    try:
        # A LoRA's supported setting beats both the checkpoint and the CLI default.
        monkeypatch.setattr(cli_args, "use_ck_attention", True)
        assert cache_types() == (FixedKVCache, qwen35.Int8FixedKVCache, FixedKVCache)
    finally:
        patcher.unpatch_model(unpatch_weights=False)
    monkeypatch.setattr(cli_args, "use_ck_attention", False)
    assert cache_types() == (qwen35.Int8FixedKVCache, FixedKVCache, qwen35.Int8FixedKVCache)
    # Reloading an unavailable setting clears the previously resolved INT8 selection.
    monkeypatch.setattr(qwen35.comfy_kitchen, "int8_attention_is_available", lambda device: False)
    sd[key] = sd[mtp_key] = _attention_config({"attention": "comfy_kitchen_int8"})
    model.load_state_dict(sd, strict=True)
    assert cache_types() == (FixedKVCache, FixedKVCache, FixedKVCache)


@pytest.mark.parametrize("seq,tree_verify", [(1, False), (3, False), (8, True)])
def test_configured_decode_preserves_causal_and_tree_visibility(monkeypatch, seq, tree_verify):
    import comfy.ldm.modules.attention as attention
    # Make the configured backend observably different from the default backend.
    @attention.wrap_attn
    def scaled_attention(q, k, v, heads, *, tau, **kwargs):
        return tau * attention.attention_pytorch(q, k, v, heads, **kwargs)

    monkeypatch.setattr(attention.comfy_kitchen, "sol_attn_is_available", lambda device: True)
    monkeypatch.setattr(attention, "attention_comfy_kitchen_sol", scaled_attention)
    attn = _gated_attention().float()
    attn.load_state_dict({"comfy_attention.config": _attention_config({"attention": "comfy_kitchen_sol", "tau": 0.25})}, strict=False)
    kv = attn.init_kv_cache(2, 24, torch.device("cpu"), torch.float32, {})
    torch.manual_seed(35)
    prefix, current = torch.randn(2, 9, 32), torch.randn(2, seq, 32)
    kv.prepare(9)
    attn(prefix, attention_mask=torch.full((9, 9), -torch.inf).triu(1),
         freqs_cis=torch.zeros(1, 1, 9, 32, 2, 2), optimized_attention=attention.attention_pytorch, past_key_value=kv)
    tree = _tree2s2() if tree_verify else None
    kv.tracker["tree"] = tree
    # Repeat after rollback; stale tree rows must not become visible.
    for start in (9, 4):
        kv.index = start
        kv.prepare(seq)
        out, _ = attn(current, freqs_cis=torch.zeros(1, 1, seq, 32, 2, 2), past_key_value=kv)
        full = torch.cat((prefix[:, :start], current), dim=1)
        mask = torch.full((start + seq, start + seq), -torch.inf).triu(1)
        parents = [-1, 0, 1, 1, 1, 0, 0, -1]
        for row in range(seq):
            ancestors = []
            r = row
            while r >= 0:
                ancestors.append(start + r)
                r = parents[r] if tree_verify else r - 1
            visible = list(range(start)) + sorted(ancestors)
            mask[start + row] = -torch.inf
            mask[start + row, visible] = 0
        expected, _ = attn(full, attention_mask=mask, freqs_cis=torch.zeros(1, 1, start + seq, 32, 2, 2),
                           optimized_attention=attention.attention_pytorch)
        torch.testing.assert_close(out, expected[:, start:])

    # The same checkpoint setting must also affect ordinary prefill/encode.
    x = torch.randn(1, 3, 32)
    freqs = torch.zeros(1, 1, 3, 32, 2, 2)
    mask = torch.full((3, 3), -torch.inf).triu(1)
    configured, _ = attn(x, attention_mask=mask, freqs_cis=freqs, optimized_attention=attention.attention_pytorch)
    attn.comfy_attention.load_state_dict({})
    default, _ = attn(x, attention_mask=mask, freqs_cis=freqs, optimized_attention=attention.attention_pytorch)
    assert default.abs().max() > 0
    torch.testing.assert_close(configured, default * 0.25)
