import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.lora  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.model_prefetch  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor  # noqa: E402


def test_combined_linear_declines_without_running_split_or_activation():
    linears = (comfy.ops.manual_cast.Linear(16, 24, bias=False), comfy.ops.manual_cast.Linear(16, 40, bias=False))
    combined = comfy.ops.CombinedLinear(linears)
    x = torch.randn(2, 16)
    original = x.clone()
    assert combined.forward(x) is NotImplemented
    assert comfy.ops.linear_input_act(combined, x, "model_owned_activation") is NotImplemented
    assert torch.equal(x, original)


def _pack_gathered(weights):
    gathered = torch.full((comfy.memory_management.vram_aligned_size(weights),), 0xA5, dtype=torch.uint8)
    views = comfy.memory_management.interpret_gathered_like(weights, gathered)
    for weight, view in zip(weights, views):
        inner_tensors, _ = weight.__tensor_flatten__()
        view.__tensor_flatten__()
        for attr in inner_tensors:
            getattr(view, attr).copy_(getattr(weight, attr))
    return views, gathered


def _gathered(layout, rows, k, **kwargs):
    weights = [QuantizedTensor.from_float(torch.randn(n, k), layout, **kwargs) for n in rows]
    views, gathered = _pack_gathered(weights)
    return weights, views, gathered


@pytest.mark.parametrize("quant_format", ["float8_e4m3fn", "float8_e5m2"])
def test_combined_linear_preserves_fp8_split_forward(monkeypatch, quant_format):
    torch.manual_seed(7)
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    linears = (ops.Linear(256, 32, bias=False), ops.Linear(256, 64, bias=False))
    layout = QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
    weights, views, gathered = _gathered(layout, (32, 64), 256, scale=1.0)
    for s, weight, view in zip(linears, weights, views):
        s.weight = torch.nn.Parameter(weight.to("meta"), requires_grad=False)
        s.quant_format = quant_format
        s.layout_type = layout
        s._v = (None, view._qdata.data_ptr(), comfy.memory_management.vram_aligned_size(view))
        s._v_weight = view
        s._v_bias = None
        s._prefetch = {"resident": True, "signature": None}
    # Exercise the resident VBAR cast path using CPU storage and offloaded meta parameters.
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(comfy.ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, device: gathered)
    combined = comfy.ops.CombinedLinear(linears)
    x = torch.randn(3, 256)
    expected = torch.cat([s(x) for s in linears], dim=-1)

    combined.prepare(x.device)
    out = combined.forward(x)
    if out is NotImplemented:
        out = torch.cat([s(x) for s in linears], dim=-1)

    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    assert combined._v_weight is None
    assert all(s._v_weight is view for s, view in zip(linears, views))


@pytest.mark.parametrize("quant_format, bits", list(comfy.ops._GROUPED_INT8_FORMATS.items()))
def test_combined_linear_combines_grouped_int8_formats(monkeypatch, quant_format, bits):
    torch.manual_seed(7)
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    linears = (ops.Linear(256, 32, bias=False), ops.Linear(256, 64, bias=False))
    layout = QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
    weights, views, gathered = _gathered(layout, (32, 64), 256, bits=bits)
    for s, weight, view in zip(linears, weights, views):
        s.weight = torch.nn.Parameter(weight.to("meta"), requires_grad=False)
        s.quant_format = quant_format
        s.layout_type = layout
        s._v = (None, view._qdata.data_ptr(), comfy.memory_management.vram_aligned_size(view))
        s._v_weight = view
        s._v_bias = None
        s._prefetch = {"resident": True, "signature": None}
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(comfy.ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, device: gathered)
    combined = comfy.ops.CombinedLinear(linears)
    x = torch.randn(3, 256)
    norm_weight = torch.ones(256)
    expected = torch.cat([s(x) for s in linears], dim=-1)
    expected_norm = torch.cat([
        comfy.ops.linear_input_act(s, x, "rms_norm", act_weight=norm_weight, act_eps=1e-6)
        for s in linears
    ], dim=-1)

    combined.prepare(x.device)
    assert combined._v_weight is not None
    assert all(s._v_weight is None for s in linears)
    out = combined.forward(x)
    out_norm = comfy.ops.linear_input_act(combined, x, "rms_norm", act_weight=norm_weight, act_eps=1e-6)
    assert out is not NotImplemented
    assert out_norm is not NotImplemented
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(out_norm, expected_norm, rtol=0, atol=0)


@pytest.mark.parametrize("quant_format, bits", [("w3a8_int8", 3), ("asym_w4a8_int8", 4)])
def test_combined_linear_keeps_codebook_shared_when_rows_match_codebook_len(monkeypatch, quant_format, bits):
    torch.manual_seed(7)
    levels = 1 << bits
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    layout = QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
    cb_a = torch.linspace(-1.0, 1.0, levels)
    cb_b = torch.linspace(-0.8, 0.8, levels)
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda device: False)

    # Identical codebooks: codebook must be shared with shape (levels,), not concatenated as rows.
    linears = (ops.Linear(256, levels, bias=False), ops.Linear(256, levels, bias=False))
    weights = [QuantizedTensor.from_float(torch.randn(levels, 256), layout, bits=bits, codebook_tensor=cb_a) for _ in range(2)]
    views, gathered = _pack_gathered(weights)
    for s, weight, view in zip(linears, weights, views):
        s.weight = torch.nn.Parameter(weight.to("meta"), requires_grad=False)
        s.quant_format = quant_format
        s.layout_type = layout
        s._v = (None, view._qdata.data_ptr(), comfy.memory_management.vram_aligned_size(view))
        s._v_weight = view
        s._v_bias = None
        s._prefetch = {"resident": True, "signature": None}
    monkeypatch.setattr(comfy.ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, device: gathered)
    combined = comfy.ops.CombinedLinear(linears)
    x = torch.randn(3, 256)
    expected = torch.cat([s(x) for s in linears], dim=-1)
    combined.prepare(x.device)
    assert combined._v_weight is not None
    assert tuple(combined._v_weight._params.codebook.shape) == (levels,)
    assert torch.equal(combined._v_weight._params.codebook, cb_a)
    torch.testing.assert_close(combined.forward(x), expected, rtol=0, atol=0)

    # Differing codebooks: prepare() must decline without mutating member weights.
    linears = (ops.Linear(256, levels, bias=False), ops.Linear(256, levels, bias=False))
    weights = [
        QuantizedTensor.from_float(torch.randn(levels, 256), layout, bits=bits, codebook_tensor=cb_a),
        QuantizedTensor.from_float(torch.randn(levels, 256), layout, bits=bits, codebook_tensor=cb_b),
    ]
    views, gathered = _pack_gathered(weights)
    for s, weight, view in zip(linears, weights, views):
        s.weight = torch.nn.Parameter(weight.to("meta"), requires_grad=False)
        s.quant_format = quant_format
        s.layout_type = layout
        s._v = (None, view._qdata.data_ptr(), comfy.memory_management.vram_aligned_size(view))
        s._v_weight = view
        s._v_bias = None
        s._prefetch = {"resident": True, "signature": None}
    monkeypatch.setattr(comfy.ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, device: gathered)
    combined = comfy.ops.CombinedLinear(linears)
    before = gathered.clone()
    combined.prepare(x.device)
    assert combined._v_weight is None
    assert all(s._v_weight is view for s, view in zip(linears, views))
    assert torch.equal(gathered, before)
    assert all(torch.equal(v.dequantize(), w.dequantize()) for v, w in zip(views, weights))


@pytest.mark.parametrize("layout, kwargs", [
    ("TensorWiseINT8Layout", {"per_channel": True, "convrot": True}),
    ("AsymW4A8Int8Layout", {"bits": 3}),
    ("AsymW4A8Int8Layout", {}),
    ("AsymW4A8Int8Layout", {"bits": 5}),
    ("AsymW4A8Int8Layout", {"bits": 6}),
])
def test_cat_gathered_concatenates_rows_in_place(layout, kwargs):
    torch.manual_seed(7)
    rows = (256, 128, 384)
    weights, views, gathered = _gathered(layout, rows, 512, **kwargs)
    combined = comfy.memory_management.cat_gathered(views, gathered)
    assert tuple(combined.shape) == (sum(rows), 512)
    assert combined._qdata.data_ptr() == gathered.data_ptr()
    assert torch.equal(combined.dequantize(), torch.cat([w.dequantize() for w in weights]))
    # Laid out like one gathered weight of the summed rows, so optimize_for_gemv's storage contract holds.
    inner_tensors, _ = combined.__tensor_flatten__()
    like = comfy.memory_management.interpret_gathered_like([combined], gathered)[0]
    like.__tensor_flatten__()
    for attr in inner_tensors:
        assert getattr(combined, attr).data_ptr() == getattr(like, attr).data_ptr()
    assert comfy.memory_management.vram_aligned_size(combined) <= gathered.numel()


def test_combined_linear_follows_members_full_precision():
    # A text encoder combines during generate (use_quantized_matmul) and then encodes with
    # full precision restored on the members; the combined weight must dequantize like they do.
    torch.manual_seed(7)
    ops = comfy.ops.mixed_precision_ops(full_precision_mm=True)
    linears = (ops.Linear(512, 128, bias=False), ops.Linear(512, 256, bias=False))
    combined = comfy.ops.CombinedLinear(linears)
    _, views, gathered = _gathered("AsymW4A8Int8Layout", (128, 256), 512)
    combined._v_weight = comfy.memory_management.cat_gathered(views, gathered)
    for s in linears:
        s._full_precision_mm = False
    assert not combined._full_precision_mm
    for s in linears:
        s._full_precision_mm = True
    assert combined._full_precision_mm
    x = torch.randn(3, 512, dtype=torch.float32)
    out = combined.forward(x)
    assert out.dtype == torch.float32
    assert torch.equal(out, torch.nn.functional.linear(x, combined._v_weight.to(dtype=torch.float32).dequantize()))


def test_combined_linear_declines_unprefetched_vbar():
    ops = comfy.ops.mixed_precision_ops(full_precision_mm=True)
    linears = (ops.Linear(512, 128, bias=False), ops.Linear(512, 256, bias=False))
    combined = comfy.ops.CombinedLinear(linears)
    _, views, gathered = _gathered("AsymW4A8Int8Layout", (128, 256), 512)
    combined._v = (None, 0, gathered.numel())
    combined._v_weight = comfy.memory_management.cat_gathered(views, gathered)
    x = torch.randn(3, 512)
    assert combined.forward(x) is NotImplemented
    for s in linears:
        s._prefetch = {"signature": None, "resident": True}
    assert torch.equal(combined.forward(x), torch.nn.functional.linear(x, combined._v_weight.dequantize()))


@pytest.fixture(params=["int8_tensorwise", *comfy.ops._GROUPED_INT8_FORMATS])
def int8_config(request):
    if request.param == "int8_tensorwise":
        return request.param, {"per_channel": True}
    return request.param, {"bits": comfy.ops._GROUPED_INT8_FORMATS[request.param]}


def test_training_prefetch_preserves_split_weights(monkeypatch, int8_config):
    torch.manual_seed(7)
    ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.float32)
    linears = (ops.Linear(256, 32, bias=False), ops.Linear(256, 64, bias=False))
    combined = comfy.ops.CombinedLinear(linears)
    quant_format, kwargs = int8_config
    layout = QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
    weights, views, host = _gathered(layout, (32, 64), 256, **kwargs)
    resident = torch.empty_like(host)
    for s, weight, view in zip(linears, weights, views):
        s.weight = torch.nn.Parameter(weight.to("meta"), requires_grad=False)
        s.quant_format = quant_format
        s.layout_type = layout
        start = view._qdata.data_ptr() - host.data_ptr()
        size = comfy.memory_management.vram_aligned_size(view)
        s._v = (None, start, size)
        s._v_signature = None
        s._pin_state = {"fast_disk": False}
        s._pins = {"weights": {"pin": host[start:start + size], "registered": True}}

    # Emulate a stable VBAR allocation on CPU, with canonical weights in the host pins.
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda device: False)
    monkeypatch.setattr(comfy.model_management, "get_offload_stream", lambda device: None)
    monkeypatch.setattr(comfy.ops, "materialize_meta_param", lambda *args: None)
    monkeypatch.setattr(comfy.ops.comfy_aimdo.model_vbar, "vbar_fault", lambda v: b"resident")
    monkeypatch.setattr(comfy.ops.comfy_aimdo.model_vbar, "vbar_unpin", lambda v: None)
    monkeypatch.setattr(comfy.ops.comfy_aimdo.torch, "aimdo_to_tensor", lambda v, device: resident[v[1]:v[1] + v[2]])
    x = torch.randn(3, 256)
    expected = torch.cat([torch.nn.functional.linear(x, w) for w in weights], dim=-1)

    # Cover a cold training pin, then training on a group left resident by inference.
    for training in (True, False, True):
        monkeypatch.setattr(comfy.model_management, "in_training", training)
        comfy.model_prefetch.pin_modules(linears, x.device, x.dtype)
        try:
            out = combined.forward(x)
            if training:
                assert out is NotImplemented
                out = torch.cat([s(x) for s in linears], dim=-1)
            else:
                assert out is not NotImplemented
                assert all(s._v_weight is None for s in linears)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
        finally:
            comfy.model_prefetch.cleanup_prefetched_modules(None, linears)


def test_single_module_cast_reloads_combined_members(monkeypatch):
    ops = comfy.ops.mixed_precision_ops()
    linears = (ops.Linear(512, 128, bias=False), ops.Linear(512, 256, bias=False))
    combined = comfy.ops.CombinedLinear(linears)
    weights, views, gathered = _gathered("TensorWiseINT8Layout", (128, 256), 512, per_channel=True)
    for index, (s, weight) in enumerate(zip(linears, weights)):
        s.weight = torch.nn.Parameter(weight, requires_grad=False)
        s._v = (None, index, 0)
        s._v_signature = object()
        s._pin_state = {"fast_disk": False}
    combined._v_weight = comfy.memory_management.cat_gathered(views, gathered)
    for s in linears:
        s._v_weight = None
    faults = []
    monkeypatch.setattr(comfy.ops.comfy_aimdo.model_vbar, "vbar_fault", lambda v: faults.append(v))
    monkeypatch.setattr(comfy.ops.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda *args: False)
    monkeypatch.setattr(comfy.pinned_memory, "get_pin", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.pinned_memory, "pin_memory", lambda *args, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "get_offload_stream", lambda device: None)
    for s, weight in zip(linears, weights):
        comfy.ops.cast_modules_with_vbar([s], None, torch.device("cpu"), None, False)
        assert combined._v_weight is None
        assert all(m._v_signature is None for m in linears)
        actual, _ = comfy.ops.resolve_cast_module_with_vbar(s, torch.float32, torch.device("cpu"), None, None, False)
        assert torch.equal(actual.dequantize(), weight.dequantize())
        del s._prefetch
    assert faults == [s._v for s in linears]


def test_cat_gathered_declines_incompatible_weights():
    torch.manual_seed(7)
    # A tensor-wise scale cannot be shared across rows.
    weights, views, gathered = _gathered("TensorWiseINT8Layout", (128, 128), 512)
    before = gathered.clone()
    assert comfy.memory_management.cat_gathered(views, gathered) is None
    assert torch.equal(gathered, before)
    assert all(torch.equal(v.dequantize(), w.dequantize()) for v, w in zip(views, weights))
    # Different K.
    a = _gathered("TensorWiseINT8Layout", (128,), 512, per_channel=True)[0][0]
    b = _gathered("TensorWiseINT8Layout", (128,), 256, per_channel=True)[0][0]
    views, gathered = _pack_gathered([a, b])
    before = gathered.clone()
    assert comfy.memory_management.cat_gathered(views, gathered) is None
    assert torch.equal(gathered, before)
    # Different grouped-INT8 bit widths (same layout and params; width is only encoded in _qdata.shape[1]).
    for mixed in (
        [
            QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=5),
            QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=6),
        ],
        [
            QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=4, codebook=False),
            QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=5),
            QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=3, codebook=False),
        ],
    ):
        views, gathered = _pack_gathered(mixed)
        before = gathered.clone()
        assert comfy.memory_management.cat_gathered(views, gathered) is None
        assert torch.equal(gathered, before)
        assert all(torch.equal(v.dequantize(), w.dequantize()) for v, w in zip(views, mixed))
    # Different codebooks for the same bit width.
    cb_a = torch.linspace(-1.0, 1.0, 8)
    cb_b = torch.linspace(-0.8, 0.8, 8)
    mixed_cb = [
        QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=3, codebook_tensor=cb_a),
        QuantizedTensor.from_float(torch.randn(128, 512), "AsymW4A8Int8Layout", bits=3, codebook_tensor=cb_b),
    ]
    views, gathered = _pack_gathered(mixed_cb)
    before = gathered.clone()
    assert comfy.memory_management.cat_gathered(views, gathered) is None
    assert torch.equal(gathered, before)
    assert all(torch.equal(v.dequantize(), w.dequantize()) for v, w in zip(views, mixed_cb))
    # Asymmetric correction tensor is (groups, N), not per-row along dim 0 even when groups == N.
    asym = [QuantizedTensor.from_float(torch.randn(16, 256), "AsymW4A8Int8Layout", bits=4, symmetric=False) for _ in range(2)]
    views, gathered = _pack_gathered(asym)
    before = gathered.clone()
    assert comfy.memory_management.cat_gathered(views, gathered) is None
    assert torch.equal(gathered, before)
    assert all(torch.equal(v.dequantize(), w.dequantize()) for v, w in zip(views, asym))
    # Out of order.
    _, views, gathered = _gathered("TensorWiseINT8Layout", (128, 128), 512, per_channel=True)
    with pytest.raises(RuntimeError):
        comfy.memory_management.cat_gathered(views[::-1], gathered)


class _Projections(torch.nn.Module):
    def __init__(self, quant_format, **kwargs):
        super().__init__()
        ops = comfy.ops.mixed_precision_ops(compute_dtype=torch.bfloat16)
        self.a = ops.Linear(512, 96, bias=False)
        self.b = ops.Linear(512, 160, bias=False)
        layout = QUANT_ALGOS[quant_format]["comfy_tensor_layout"]
        for layer in (self.a, self.b):
            weight = QuantizedTensor.from_float(
                torch.randn(layer.out_features, 512, dtype=torch.bfloat16) * 0.03, layout, **kwargs,
            )
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            layer.quant_format = quant_format
            layer.layout_type = weight.layout_cls
            layer.comfy_gemv_optimized = True
        self.combined = comfy.ops.CombinedLinear((self.a, self.b))

    def get_dynamic_vram__units(self):
        return [self], []

    def forward(self, x):
        ab = self.combined.forward(x)
        return torch.cat((self.a(x), self.b(x)), dim=-1) if ab is NotImplemented else ab


@pytest.mark.parametrize("warm_inference", [False, True], ids=["cold", "warm"])
def test_dynamic_vram_training_prefetch(monkeypatch, int8_config, warm_inference):
    if not comfy.memory_management.aimdo_enabled or not torch.cuda.is_available():
        pytest.skip("requires initialized DynamicVRAM")

    device = torch.device("cuda:0")
    if not comfy.model_management.NUM_STREAMS or not comfy.model_management.device_supports_non_blocking(device):
        pytest.skip("requires asynchronous prefetch")

    torch.manual_seed(53)
    quant_format, kwargs = int8_config
    model = _Projections(quant_format, **kwargs)
    members = model.combined.linears
    canonical = [s.weight._qdata.clone() for s in members]
    patcher = comfy.model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
    x = torch.randn(3, 512, device=device, dtype=torch.bfloat16)
    expected = torch.cat([torch.nn.functional.linear(x, s.weight.to(device)) for s in members], dim=-1)

    def step(training):
        monkeypatch.setattr(comfy.model_management, "in_training", training)
        queue = comfy.model_prefetch.make_prefetch_queue([model], device, {"prefetch_dynamic_vbars": True})
        assert queue is not None
        try:
            comfy.model_prefetch.prefetch_queue_pop(queue, device, model, x.dtype)
            out = model(x)
            assert (model.combined._v_weight is None) == training
            assert all((s._v_weight is not None) == training for s in members)
            comfy.model_prefetch.prefetch_queue_pop(queue, device, None)
        finally:
            comfy.model_prefetch.cleanup_prefetch_queues()
        assert not any(flags & 2 for flags in model.a._v[0].get_residency())
        assert all(not hasattr(s, "_prefetch") for s in members)
        return out

    try:
        patcher.partially_load(device)
        assert all(s._v is not None for s in members)
        prior = step(training=False) if warm_inference else None
        split = step(training=True)
        torch.testing.assert_close(split, expected)

        # Train only the residual adapter, keeping the quantized base and its input frozen.
        adapter = torch.nn.Sequential(
            torch.nn.Linear(512, 4, bias=False, device=device, dtype=x.dtype),
            torch.nn.Linear(4, 256, bias=False, device=device, dtype=x.dtype),
        )
        optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
        before = [p.detach().clone() for p in adapter.parameters()]
        loss = (split + adapter(x)).float().square().mean()
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        for old, p in zip(before, adapter.parameters()):
            assert torch.isfinite(p.grad).all() and p.grad.any()
            assert not torch.equal(p, old)

        resumed = step(training=False)
        assert torch.equal(resumed, step(training=False))
        if prior is not None:
            assert torch.equal(resumed, prior)
    finally:
        torch.cuda.synchronize()
        patcher.unpatch_model(unpatch_weights=True)
    assert all(torch.equal(s.weight._qdata, original) for s, original in zip(members, canonical))


def test_int8_combined_on_hit_reloaded_on_partial_miss_including_lora():
    if not comfy.memory_management.aimdo_enabled or not torch.cuda.is_available():
        pytest.skip("requires initialized DynamicVRAM")

    torch.manual_seed(53)
    device = torch.device("cuda:0")
    model = _Projections("int8_tensorwise", per_channel=True, convrot=True, convrot_groupsize=256)
    members = (model.a, model.b)
    canonical = [(s.weight._qdata.to(device), s.weight.params.scale.flatten().to(device)) for s in members]
    base = comfy.model_patcher.ModelPatcherDynamic(model, device, torch.device("cpu"))
    patches = comfy.lora.load_lora({
        "a.lora_up.weight": torch.randn(96, 4) * 0.1,
        "a.lora_down.weight": torch.randn(4, 512) * 0.1,
    }, {"a": "a.weight"})
    lora = base.clone()
    lora.add_patches(patches, strength_patch=0.75)
    x = torch.randn(3, 512, device=device, dtype=torch.bfloat16)

    def assert_unpinned():
        assert not any(flags & 2 for flags in model.a._v[0].get_residency())

    def step(combined, expected=None):
        comfy.model_prefetch.pin_modules(members, device, x.dtype)
        try:
            assert (model.combined._v_weight is not None) == combined
            out = model(x)
            if combined:
                assert all(s._v_weight is None for s in members)
                if expected:
                    # The combined weight is the members' canonical bytes, back to back.
                    weight = model.combined._v_weight
                    assert torch.equal(weight._qdata, torch.cat([q for q, _ in expected]))
                    assert torch.equal(weight.params.scale.flatten(), torch.cat([s for _, s in expected]))
            return out.clone()
        finally:
            comfy.model_prefetch.cleanup_prefetched_modules(model, members)
            assert_unpinned()

    try:
        base.partially_load(device)
        # An unprefetched member forward casts only itself and must not leave its peers pinned.
        split = torch.cat((model.a(x), model.b(x)), dim=-1)
        assert_unpinned()
        # The first pin after a load misses, resolves and combines in the same pin.
        results = [split, step(True, canonical), step(True, canonical)]
        results += [model(x)]
        assert model.combined._v_weight is None
        assert_unpinned()
        results += [step(True, canonical)]
        # A member missing from a combined group reloads the group's canonical bytes and recombines.
        model.b._v_signature = None
        results += [step(True, canonical)]
        assert all(torch.equal(results[0], r) for r in results[1:])

        # The baked patch is what gets combined.
        lora.partially_load(device)
        patched = [step(True), step(True)]
        assert torch.equal(patched[0], patched[1])
        assert not torch.equal(results[0], patched[0])

        base.partially_load(device)
        assert torch.equal(results[0], step(True, canonical))
    finally:
        torch.cuda.synchronize()
        base.unpatch_model(unpatch_weights=True)
