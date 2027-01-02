import json
import weakref

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy.weight_adapter import BypassForwardHook, LoKrAdapter, LoRAAdapter  # noqa: E402
from comfy.weight_adapter.bypass import low_rank_terms  # noqa: E402

FEATURES, RANK, ROWS = 256, 8, 50
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)
    with torch.inference_mode():
        yield


def linear(in_features, out_features, quantized, dtype=torch.float32):
    ops = comfy.ops.mixed_precision_ops({}, dtype) if quantized else comfy.ops.manual_cast
    module = ops.Linear(in_features, out_features, bias=False, dtype=dtype, device="cpu")
    value = torch.randn(out_features, in_features) * in_features ** -0.5
    if quantized:
        weight = QuantizedTensor.from_float(value, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=256)
        conf = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode()
        state = {"weight": weight._qdata, "weight_scale": weight._params.scale,
                 "comfy_quant": torch.tensor(list(conf), dtype=torch.uint8)}
    else:
        state = {"weight": value.to(dtype)}
    module.load_state_dict(state)
    return module.requires_grad_(False)


def lora(in_features, out_features, alpha=4.0, dora=None, reshape=None):
    weights = (torch.randn(out_features, RANK) * 0.1, torch.randn(RANK, in_features) * 0.1, alpha, None, dora, reshape)
    return LoRAAdapter(set(), weights)


def delta(adapter, strength):
    up, down, alpha = adapter.weights[:3]
    return strength * alpha / RANK * up @ down


def inject(module, *adapters):
    hooks = [BypassForwardHook(module, adapter, multiplier=strength) for adapter, strength in adapters]
    for hook in hooks:
        hook.inject()
    return hooks


def fused_kernel(monkeypatch):
    """The fused kernel needs a GPU, an equivalent of separate operations replaces it."""
    calls = []

    def kernel(x, weight, bias, input_act, act_weight, act_eps, residual, residual_scale):
        calls.append(1)
        out = torch.nn.functional.linear(comfy.ops._eager_input_act(x, input_act, act_weight, act_eps), weight.dequantize(), bias)
        return out if residual is None else residual + out * residual_scale

    monkeypatch.setattr(comfy.ops, "_try_quantized_linear_input_act", kernel)
    return calls


@pytest.mark.parametrize("quantized", [False, True])
def test_forward_adds_every_adapter(quantized):
    module = linear(FEATURES, 128, quantized)
    x = torch.randn(2, ROWS, FEATURES)
    base = module(x)
    first, second = lora(FEATURES, 128), lora(FEATURES, 128)
    inject(module, (first, 0.6), (second, -1.5))
    expected = base + x @ (delta(first, 0.6) + delta(second, -1.5)).T
    torch.testing.assert_close(module(x), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("input_act", [None, "swiglu", "rms_norm"])
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("rows", [ROWS, 3])
def test_fused_layer_stays_fused(monkeypatch, input_act, residual, rows):
    monkeypatch.setattr(comfy.ops, "LOW_RANK_ROWS", 16)
    module = linear(FEATURES, 128, True)
    x = torch.randn(rows, FEATURES * (2 if input_act == "swiglu" else 1))
    act_weight = torch.rand(FEATURES) + 0.5 if input_act == "rms_norm" else None
    extra = {"residual": torch.randn(rows, 128), "residual_scale": torch.randn(128)} if residual else {}
    original = {k: v.clone() for k, v in extra.items()}
    calls = fused_kernel(monkeypatch)
    base = comfy.ops.linear_input_act(module, x, input_act, act_weight, 1e-6, **extra)

    first, second = lora(FEATURES, 128), lora(FEATURES, 128)
    inject(module, (first, 0.6), (second, 1.0))
    calls.clear()
    monkeypatch.setattr(module, "forward_comfy_cast_weights", lambda *a, **k: pytest.fail())
    out = comfy.ops.linear_input_act(module, x, input_act, act_weight, 1e-6, **extra)
    assert calls
    added = comfy.ops._eager_input_act(x, input_act, act_weight, 1e-6) @ (delta(first, 0.6) + delta(second, 1.0)).T
    torch.testing.assert_close(out, base + added * extra.get("residual_scale", 1.0), rtol=1e-4, atol=1e-5)
    assert all(torch.equal(extra[k], original[k]) for k in extra)


def test_bf16_error_is_not_larger_than_with_a_temporary():
    module = linear(FEATURES, 128, False, torch.bfloat16)
    x = torch.randn(400, FEATURES).bfloat16()
    adapter = lora(FEATURES, 128)
    adapter.weights = tuple(w.bfloat16() if isinstance(w, torch.Tensor) else w for w in adapter.weights)
    exact = x.float() @ (module.weight.float() + delta(LoRAAdapter(set(), tuple(
        w.float() if isinstance(w, torch.Tensor) else w for w in adapter.weights)), 0.7)).T
    base = module(x)
    hook, = inject(module, (adapter, 0.7))
    separate = base + adapter.h(x, base)
    assert (module(x).float() - exact).square().mean() <= 1.05 * (separate.float() - exact).square().mean()


def test_forward_makes_no_temporary_of_the_output_size():
    module = linear(FEATURES, 4096, False)
    inject(module, (lora(FEATURES, 4096), 1.0))
    x = torch.randn(64, FEATURES)


    class Sizes(torch.utils._python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            if isinstance(out, torch.Tensor) and out.numel() >= 64 * 4096:
                storages.setdefault(out.untyped_storage()._cdata, out)
            return out

    storages = {}
    with Sizes():
        module(x)
    sizes = [s for s in storages.values() if s.untyped_storage()._cdata != module.weight.untyped_storage()._cdata]
    assert len(sizes) == 1


@pytest.mark.parametrize("case", ["wrapper below", "wrapper above", "forward hook", "other adapter", "force_forward"])
def test_other_users_of_the_layer_are_not_skipped(case):
    module = linear(FEATURES, 128, True)
    seen = []
    inner = module.forward

    def wrapper(x, _next=None):
        seen.append(1)
        return (_next or inner)(x)

    if case == "wrapper below":
        module.forward = wrapper
    elif case == "force_forward":
        module.comfy_force_forward = True
    inject(module, (lora(FEATURES, 128), 1.0))
    if case == "wrapper above":
        hooked = module.forward
        module.forward = lambda x: wrapper(x, hooked)
    elif case == "forward hook":
        module.register_forward_hook(lambda *a: seen.append(1))
    elif case == "other adapter":
        w1, w2 = torch.randn(2, 2), torch.randn(64, 128)
        inject(module, (LoKrAdapter(set(), (w1, w2, 1.0, None, None, None, None, None, None)), 1.0))
    assert low_rank_terms(module) is None
    x = torch.randn(ROWS, FEATURES * 2)
    out = comfy.ops.linear_input_act(module, x, "swiglu")
    torch.testing.assert_close(out, module(comfy.ops._eager_input_act(x, "swiglu")))
    assert bool(seen) == ("wrapper" in case or case == "forward hook")


def test_eject_leaves_the_module_as_it_was():
    module = linear(FEATURES, 128, True)
    hooks = inject(module, (lora(FEATURES, 128), 1.0), (lora(FEATURES, 128), 1.0))
    for hook in reversed(hooks):
        hook.eject()
    assert "forward" not in module.__dict__ and not module.comfy_force_forward

    def replaced(x):
        return x
    module.forward = replaced
    hook, = inject(module, (lora(FEATURES, 128), 1.0))
    hook.eject()
    assert module.forward is replaced


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = linear(FEATURES, 128, False)
        self.other = linear(FEATURES, 128, False)
        self.device = CPU
        self.model_lowvram = False
        self.lowvram_patch_counter = 0
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.current_weight_patches_uuid = None


@pytest.fixture
def load_bypass(monkeypatch):
    monkeypatch.setattr(comfy.lora, "model_lora_keys_unet", lambda model, key_map: key_map)
    monkeypatch.setattr(comfy.lora_convert, "convert_lora", lambda lora: lora)
    monkeypatch.setattr(comfy.lora, "load_lora", lambda lora, key_map: lora)
    return lambda patcher, patches, strength: comfy.sd.load_bypass_lora_for_models(patcher, None, patches, strength, 0)[0]


def run(patcher, x):
    patcher.patch_model()
    try:
        return patcher.model.layer(x)
    finally:
        patcher.detach()


def test_loading_two_loras_applies_both(load_bypass):
    model = Model()
    x = torch.randn(ROWS, FEATURES)
    base, weight = model.layer(x), model.layer.weight.clone()
    first, second = lora(FEATURES, 128), lora(FEATURES, 128)
    one = load_bypass(comfy.model_patcher.ModelPatcher(model, CPU, CPU), {"layer.weight": first}, 1.0)
    two = load_bypass(one, {"layer.weight": second}, 0.5)
    for _ in range(2):
        torch.testing.assert_close(run(two, x), base + x @ (delta(first, 1.0) + delta(second, 0.5)).T, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(run(one, x), base + x @ delta(first, 1.0).T, rtol=1e-4, atol=1e-5)
        assert torch.equal(model.layer(x), base) and torch.equal(model.layer.weight, weight)


@pytest.mark.parametrize("kind", ["dora", "part of a weight"])
def test_adapters_that_need_the_weight_are_patched(load_bypass, kind):
    x = torch.randn(ROWS, FEATURES)
    if kind == "dora":
        patches = {"layer.weight": lora(FEATURES, 128, dora=torch.rand(128, 1) + 0.5)}
    else:
        patches = {("layer.weight", (0, 32, 64)): lora(FEATURES, 64)}
    model = Model()
    expected = comfy.model_patcher.ModelPatcher(model, CPU, CPU)
    expected.add_patches(patches, 0.8)
    base, merged = model.layer(x), run(expected, x)
    assert not torch.allclose(base, merged)
    patcher = load_bypass(comfy.model_patcher.ModelPatcher(model, CPU, CPU), patches, 0.8)
    assert torch.equal(run(patcher, x), merged)


def test_output_of_a_replaced_forward_is_not_changed():
    module = linear(FEATURES, 128, False)
    x = torch.randn(ROWS, FEATURES)
    cached = module(x)
    module.forward = lambda x: cached
    before = cached.clone()
    inject(module, (lora(FEATURES, 128), 1.0))
    assert not torch.equal(module(x), before)
    assert torch.equal(cached, before)


def test_strength_changes_of_an_active_adapter_are_used():
    module = linear(FEATURES, 128, False)
    x = torch.randn(ROWS, FEATURES)
    base = module(x)
    adapter = lora(FEATURES, 128)
    inject(module, (adapter, 1.0))
    adapter.multiplier = -0.25
    torch.testing.assert_close(module(x), base + x @ delta(adapter, -0.25).T, rtol=1e-4, atol=1e-5)
    assert low_rank_terms(module)[0].scale == -0.25 * 4.0 / RANK


def test_global_hooks_prevent_direct_weight_dispatch():
    module = linear(FEATURES, 128, True)
    inject(module, (lora(FEATURES, 128), 1.0))
    assert low_rank_terms(module)
    handle = torch.nn.modules.module.register_module_forward_hook(lambda *_: None)
    try:
        assert low_rank_terms(module) is None
    finally:
        handle.remove()


def test_no_grad_keeps_adapter_arithmetic_and_module_calls():
    with torch.inference_mode(False), torch.no_grad():
        module = linear(FEATURES, 128, True)
        inject(module, (lora(FEATURES, 128), 0.7))
        assert low_rank_terms(module) is None
        x = torch.randn(ROWS, FEATURES * 2)
        assert torch.equal(comfy.ops.linear_input_act(module, x, "swiglu"), module(comfy.ops._eager_input_act(x, "swiglu")))


def test_scalar_alpha_is_not_rounded_to_the_compute_dtype():
    module = linear(FEATURES, 128, False, torch.bfloat16)
    alpha = torch.tensor(4.01)  # not representable in bf16
    adapter = lora(FEATURES, 128, alpha)
    inject(module, (adapter, 0.6))
    assert adapter.weights[2] is alpha
    assert adapter.weights[0].dtype == torch.bfloat16
    (term,) = low_rank_terms(module)
    assert term.scale == pytest.approx(0.6 * float(alpha) / RANK)


@pytest.mark.parametrize("residual", [False, True])
def test_expanded_input_is_released_when_the_layer_cannot_be_fused(residual):
    class Adapter(LoRAAdapter):  # not a plain LoRA, it has to run through the forward of the layer
        def h(self, x, base_out):
            assert expanded() is None
            return super().h(x, base_out)

    def expand():
        nonlocal expanded
        out = torch.cat((x, torch.ones_like(x)), dim=-1)
        expanded = weakref.ref(out)
        return out

    module = linear(FEATURES, 128, True)
    x, expanded = torch.randn(ROWS, FEATURES), None
    extra = {"residual": torch.randn(ROWS, 128), "residual_scale": torch.randn(128)} if residual else {}
    adapter = lora(FEATURES, 128)
    expected = module(comfy.ops._eager_input_act(expand(), "swiglu", None, 0.0))
    expected = expected + comfy.ops._eager_input_act(expand(), "swiglu", None, 0.0) @ delta(adapter, 0.6).T
    if residual:
        expected = extra["residual"] + expected * extra["residual_scale"]
    inject(module, (Adapter(set(), adapter.weights), 0.6))
    assert low_rank_terms(module) is None
    torch.testing.assert_close(comfy.ops.linear_input_act(module, expand(), "swiglu", **extra), expected, rtol=1e-4, atol=1e-5)
