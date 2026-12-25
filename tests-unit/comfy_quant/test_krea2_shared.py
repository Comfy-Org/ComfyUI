"""Krea 2 projection dispatch and compatibility with ordinary mixed precision."""
import json
from unittest.mock import patch

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import ops
from comfy.ldm.krea2 import model
from comfy.quant_ops import QuantizedTensor
from comfy.utils import convert_old_quants


def load(module, device):
    layers = {}
    sd = {}
    for name, linear in module.named_children():
        if isinstance(linear, ops.MixedPrecisionOp):
            value = torch.randn(linear.out_features, linear.in_features, dtype=torch.float16, device=device)
            w = QuantizedTensor.from_float(value, "TensorWiseINT8Layout", per_channel=True,
                                           convrot=True, convrot_groupsize=256)
            sd[name + ".weight"] = w._qdata
            sd[name + ".weight_scale"] = w._params.scale
            layers[name] = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
    sd, _ = convert_old_quants(sd, metadata={"_quantization_metadata": json.dumps({"layers": layers})})
    module.load_state_dict(sd, strict=False)


@pytest.mark.parametrize("kind", ["mlp", "attention"])
@torch.inference_mode()
def test_projection_group(kind, monkeypatch):
    operations = ops.mixed_precision_ops({}, compute_dtype=torch.float16)
    if kind == "mlp":
        m = model.SwiGLU(768, 2, operations=operations, device="cpu")
        members = m.gate, m.up
    else:
        m = model.Attention(768, 6, 2, operations=operations, device="cpu")
        members = m.wq, m.wk, m.wv, m.gate
    load(m, "cpu")
    x = torch.randn(1, 5, 768, dtype=torch.float16)
    expected = tuple(layer(x) for layer in members)
    calls = []

    def provider(src, weights):
        assert src is x
        calls.append(len(weights))
        return tuple(torch.nn.functional.linear(src, w) for w in weights)

    layout = members[0].weight.layout_cls
    monkeypatch.setattr(layout, "linear_shared_input", staticmethod(provider), raising=False)
    project = operations.Linear.shared_int8_input
    actual = project(x, members)
    assert calls == [len(members)]
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))
    for member in members:
        for name, value in (("pre_quant_scale", 1.), ("_full_precision_mm", True),
                            ("weight_function", [lambda v: v]), ("comfy_force_cast_weights", True),
                            ("forward", lambda v: v)):
            with patch.object(member, name, value, create=True):
                assert project(x, members) is NotImplemented
        with member.register_forward_pre_hook(lambda *args: None):
            assert project(x, members) is NotImplemented
    with torch.nn.modules.module.register_module_forward_hook(lambda *args: None):
        assert project(x, members) is NotImplemented
    with torch.inference_mode(False):
        assert project(x, members) is NotImplemented
    with patch.object(ops.comfy.model_management, "in_training", True):
        assert project(x, members) is NotImplemented
    assert calls == [len(members)]
    if kind == "mlp":
        monkeypatch.setattr(model, "_SHARE_INT8", False)
        control = m(x)
        monkeypatch.setattr(model, "_SHARE_INT8", True)
        monkeypatch.setattr(model, "_project_group", lambda src, *mods: project(src, mods))
        assert torch.equal(m(x), control)
        with m.up.register_forward_hook(lambda *args: calls.append("hook")):
            assert torch.equal(m(x), control)
        assert calls == [2, 2, "hook"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_cuda_swiglu(monkeypatch):
    m = model.SwiGLU(768, 2, operations=ops.mixed_precision_ops({}, compute_dtype=torch.float16), device="cuda")
    load(m, "cuda")
    if not hasattr(m.gate.weight.layout_cls, "linear_shared_input"):
        pytest.skip("Kitchen provider unavailable")
    x = torch.randn(1, 257, 768, device="cuda", dtype=torch.float16)
    monkeypatch.setattr(model, "_SHARE_INT8", False)
    expected = m(x)
    monkeypatch.setattr(model, "_SHARE_INT8", True)
    with patch.object(model, "_report_group") as report:
        assert torch.equal(m(x), expected)
        report.assert_called_once_with(768, 2, True)


@torch.inference_mode()
def test_prepared_gate_preserves_module_cast_and_hooks(monkeypatch):
    operations = ops.mixed_precision_ops({}, compute_dtype=torch.float16)
    m = model.SwiGLU(768, 2, operations=operations, device="cpu")
    load(m, "cpu")
    x = torch.randn(2, 9, 768, dtype=torch.float16)
    control = m(x)
    casts = []
    actual_context = ops.CastBiasWeightContext

    class CastSpy(actual_context):
        def __enter__(self):
            result = super().__enter__()
            casts.append("enter")
            return result

        def __exit__(self, *exc):
            casts.append("exit")
            return super().__exit__(*exc)

    def prepare(gate, up, weight, transform):
        assert transform == "swiglu"
        assert casts[-1] == "enter"
        active = torch.nn.functional.silu(gate) * up

        def project():
            assert casts[-1] == "enter"
            return torch.nn.functional.linear(active, weight)

        return project

    monkeypatch.setattr(ops, "CastBiasWeightContext", CastSpy)
    monkeypatch.setattr(m.down.weight.layout_cls, "prepare_gated_linear", staticmethod(prepare), raising=False)
    monkeypatch.setattr(model, "_SHARE_INT8", True)
    monkeypatch.setattr(model, "_project_group", lambda src, *mods: tuple(layer(src) for layer in mods))
    monkeypatch.setattr(model, "_prepare_gate", lambda a, b, linear, transform: linear.gated_int8_input(a, b, transform))
    assert torch.equal(m(x), control)
    assert casts == ["enter", "exit"] * 3

    with m.down.register_forward_hook(lambda module, args, output: output + 1):
        assert torch.equal(m(x), control + 1)
    for name in ("weight_function", "bias_function"):
        with patch.object(m.down, name, [lambda t: t]):
            with m.down.gated_int8_input(x, x, "swiglu") as (reason, project):
                assert (reason, project) == ("module_policy", NotImplemented)

    def fail(*args):
        raise RuntimeError("quantization error")

    monkeypatch.setattr(m.down.weight.layout_cls, "prepare_gated_linear", staticmethod(fail))
    with pytest.raises(RuntimeError, match="quantization error"):
        m(x)
    assert casts[-2:] == ["enter", "exit"]


@torch.inference_mode()
def test_attention_gate_receives_hook_output(monkeypatch):
    operations = ops.mixed_precision_ops({}, compute_dtype=torch.float16)
    m = model.Attention(768, 6, 2, operations=operations, device="cpu")
    load(m, "cpu")
    m.qknorm.qnorm.scale.zero_()
    m.qknorm.knorm.scale.zero_()
    x = torch.randn(2, 9, 768, dtype=torch.float16)
    attn = torch.randn_like(x)
    patched = attn + 0.125
    transformer_options = {"block_index": 0, "patches": {"attn1_output_patch": [lambda out, opts: patched]}}
    monkeypatch.setattr(model, "optimized_attention_masked", lambda *args, **kwargs: attn)
    control = m(x, transformer_options=transformer_options)
    seen = []

    def prepare(out, gate, weight, transform):
        assert out is patched and transform == "sigmoid_gate"
        seen.append(transform)
        active = out * gate.sigmoid()
        return lambda: torch.nn.functional.linear(active, weight)

    monkeypatch.setattr(m.wo.weight.layout_cls, "prepare_gated_linear", staticmethod(prepare), raising=False)
    monkeypatch.setattr(model, "_prepare_gate", lambda a, b, linear, transform: linear.gated_int8_input(a, b, transform))
    assert torch.equal(m(x, transformer_options=transformer_options), control)
    assert seen == ["sigmoid_gate"]


@pytest.mark.parametrize("training, patched, expected_scope", [
    (False, False, True),
    (False, True, False),
    (True, False, False),
])
def test_native_forward_preserves_allocation_scope(monkeypatch, training, patched, expected_scope):
    from contextlib import contextmanager

    m = model.SingleStreamDiT.__new__(model.SingleStreamDiT)
    torch.nn.Module.__init__(m)
    x = torch.zeros(1, 16, 2, 2)
    timestep = torch.ones(1)
    context = torch.zeros(1, 1, 1)
    references = [x.clone()]
    options = {"patches": {"attn1_output_patch": [lambda out, opts: out]}} if patched else {}
    events = []

    @contextmanager
    def scope(device):
        assert device == x.device
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def native(src, ts, ctx, mask, refs, opts, **kwargs):
        assert src is x and ts is timestep and ctx is context
        assert mask is None and refs is references and opts is options
        assert kwargs == {"ref_latents_method": "index"}
        events.append("forward")
        return src

    monkeypatch.setattr(model.comfy.model_management, "in_training", training)
    monkeypatch.setattr(model.comfy.model_prefetch, "malloc_graph_scope", scope)
    monkeypatch.setattr(m, "_forward_native", native)
    assert m(x, timestep, context, ref_latents=references,
             transformer_options=options, ref_latents_method="index") is x
    assert events == (["enter", "forward", "exit"] if expected_scope else ["forward"])
