import types

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
from comfy.weight_adapter.bypass import BypassForwardHook  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402

IN_FEATURES, OUT_FEATURES, RANK, TOKENS = 8, 12, 4, 17


@pytest.fixture(autouse=True)
def cpu_device(monkeypatch):
    # inject() moves adapter weights to the compute device; keep them with the
    # CPU module these tests build.
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))


def make_adapter(alpha=2.0, mid=None, dtype=torch.float32):
    generator = torch.Generator().manual_seed(7)
    up = torch.randn(OUT_FEATURES, RANK, generator=generator, dtype=dtype)
    down = torch.randn(RANK, IN_FEATURES, generator=generator, dtype=dtype)
    return LoRAAdapter(set(), (up, down, alpha, mid, None, None))


def reference(module_forward, adapter, x):
    up, down, alpha, mid = adapter.weights[:4]
    hidden = F.linear(x, down.to(x.dtype))
    if mid is not None:
        hidden = F.linear(hidden, mid.to(x.dtype))
    scale = (1.0 if alpha is None else alpha / down.shape[0]) * adapter.multiplier
    return module_forward(x) + F.linear(hidden, up.to(x.dtype)) * scale


class OutputSizedResults(TorchDispatchMode):
    """Records the storage of every op result shaped like the layer's output."""

    def __init__(self, shape):
        super().__init__()
        self.shape = torch.Size(shape)
        self.storages = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if isinstance(result, torch.Tensor) and result.shape == self.shape:
            self.storages.add(result.untyped_storage().data_ptr())
        return result


def hooked_linear(adapter, multiplier=1.0, dtype=torch.float32):
    torch.manual_seed(3)
    module = nn.Linear(IN_FEATURES, OUT_FEATURES, dtype=dtype)
    original = module.forward
    hook = BypassForwardHook(module, adapter, multiplier=multiplier)
    hook.inject()
    return module, original, hook


@pytest.mark.parametrize("multiplier", [1.0, -0.5])
@pytest.mark.parametrize("mid", [None, "tucker"])
def test_inference_matches_reference(multiplier, mid):
    mid = torch.randn(RANK, RANK, generator=torch.Generator().manual_seed(5)) if mid else None
    adapter = make_adapter(mid=mid)
    module, original, hook = hooked_linear(adapter, multiplier)
    x = torch.randn(1, TOKENS, IN_FEATURES)
    before = x.clone()
    try:
        with torch.no_grad():
            torch.testing.assert_close(module(x), reference(original, adapter, x))
    finally:
        hook.eject()
    assert torch.equal(x, before)


def test_inference_allocates_one_output_sized_tensor():
    # The bypass forward used to hold base_out, up(down(x)), its scaled copy and
    # their sum: four output-sized tensors, three alive at once.
    module, _, hook = hooked_linear(make_adapter())
    x = torch.randn(1, TOKENS, IN_FEATURES)
    try:
        with torch.no_grad(), OutputSizedResults((1, TOKENS, OUT_FEATURES)) as results:
            out = module(x)
    finally:
        hook.eject()
    assert results.storages == {out.untyped_storage().data_ptr()}


def test_strength_change_after_inject_is_used():
    adapter = make_adapter()
    module, original, hook = hooked_linear(adapter, 1.0)
    x = torch.randn(TOKENS, IN_FEATURES)
    try:
        adapter.multiplier = 0.25
        with torch.no_grad():
            torch.testing.assert_close(module(x), reference(original, adapter, x))
    finally:
        hook.eject()


def test_gradients_flow_with_grad_enabled():
    adapter = make_adapter()
    module, original, hook = hooked_linear(adapter)
    x = torch.randn(TOKENS, IN_FEATURES, requires_grad=True)
    try:
        out = module(x)
        expected = reference(original, adapter, x)
        torch.testing.assert_close(out, expected)
        (grad,) = torch.autograd.grad(out.square().sum(), x)
        (expected_grad,) = torch.autograd.grad(expected.square().sum(), x)
        torch.testing.assert_close(grad, expected_grad)
    finally:
        hook.eject()


def test_forward_returning_its_input_leaves_input_untouched():
    adapter = LoRAAdapter(set(), (torch.randn(IN_FEATURES, RANK), torch.randn(RANK, IN_FEATURES), 2.0, None, None, None))
    adapter.multiplier = 1.0
    x = torch.randn(TOKENS, IN_FEATURES)
    before = x.clone()
    with torch.no_grad():
        out = adapter.bypass_forward(lambda value: value, x)
        torch.testing.assert_close(out, reference(lambda value: value, adapter, before))
    assert torch.equal(x, before)


def test_noncontiguous_base_output_is_not_written():
    adapter = make_adapter()
    adapter.multiplier = 1.0
    base = torch.randn(OUT_FEATURES, TOKENS).t()
    before = base.clone()
    x = torch.randn(TOKENS, IN_FEATURES)
    with torch.no_grad():
        out = adapter.bypass_forward(lambda value: base, x)
        torch.testing.assert_close(out, reference(lambda value: before, adapter, x))
    assert torch.equal(base, before)


def test_instance_h_override_is_respected():
    adapter = make_adapter()
    module, original, hook = hooked_linear(adapter)
    delta = torch.randn(TOKENS, OUT_FEATURES)
    adapter.h = types.MethodType(lambda self, x, base_out: delta, adapter)
    x = torch.randn(TOKENS, IN_FEATURES)
    try:
        with torch.no_grad():
            torch.testing.assert_close(module(x), original(x) + delta)
    finally:
        hook.eject()


def test_conv_layer_matches_reference():
    # Output width equals out_channels, so only the is_conv guard keeps conv
    # layers off the linear in-place path.
    module = nn.Conv2d(4, 6, 3, padding=1, bias=False)
    up = torch.randn(6, 2)
    down = torch.randn(2, 4 * 9)
    adapter = LoRAAdapter(set(), (up, down, 3.0, None, None, None))
    original = module.forward
    hook = BypassForwardHook(module, adapter, multiplier=-0.5)
    hook.inject()
    x = torch.randn(1, 4, 6, 6)
    try:
        with torch.no_grad():
            hidden = F.conv2d(x, down.view(2, 4, 3, 3), padding=1)
            expected = original(x) + F.conv2d(hidden, up.view(6, 2, 1, 1)) * -0.75
            torch.testing.assert_close(module(x), expected)
    finally:
        hook.eject()


def test_class_level_h_patch_is_respected(monkeypatch):
    adapter = make_adapter()
    module, original, hook = hooked_linear(adapter)
    delta = torch.randn(TOKENS, OUT_FEATURES)
    monkeypatch.setattr(LoRAAdapter, "h", lambda self, x, base_out: delta)
    x = torch.randn(TOKENS, IN_FEATURES)
    try:
        with torch.no_grad():
            torch.testing.assert_close(module(x), original(x) + delta)
    finally:
        hook.eject()


def test_subclass_h_override_is_respected():
    delta = torch.randn(TOKENS, OUT_FEATURES)

    class Shifted(LoRAAdapter):
        def h(self, x, base_out):
            return delta

    reference_adapter = make_adapter()
    adapter = Shifted(set(), reference_adapter.weights)
    module, original, hook = hooked_linear(adapter)
    x = torch.randn(TOKENS, IN_FEATURES)
    try:
        with torch.no_grad():
            torch.testing.assert_close(module(x), original(x) + delta)
    finally:
        hook.eject()


def test_tensor_alpha_keeps_generic_path():
    adapter = make_adapter(alpha=torch.tensor(2.0))
    module, original, hook = hooked_linear(adapter, 0.5)
    x = torch.randn(TOKENS, IN_FEATURES)
    try:
        with torch.no_grad():
            torch.testing.assert_close(module(x), reference(original, adapter, x))
    finally:
        hook.eject()


def test_base_output_of_other_dtype_is_not_written():
    adapter = make_adapter()
    adapter.multiplier = 1.0
    x = torch.randn(TOKENS, IN_FEATURES, dtype=torch.bfloat16)
    base = torch.randn(TOKENS, OUT_FEATURES)
    before = base.clone()
    with torch.no_grad():
        out = adapter.bypass_forward(lambda value: base, x)
    assert torch.equal(base, before)
    assert out.dtype == torch.float32


def test_base_output_viewing_its_input_is_not_written():
    adapter = make_adapter()
    adapter.multiplier = 1.0
    storage = torch.randn(TOKENS * (IN_FEATURES + OUT_FEATURES))
    x = storage[: TOKENS * IN_FEATURES].view(TOKENS, IN_FEATURES)
    base = storage[TOKENS * IN_FEATURES:].view(TOKENS, OUT_FEATURES)
    before = storage.clone()
    with torch.no_grad():
        adapter.bypass_forward(lambda value: base, x)
    assert torch.equal(storage, before)


def test_base_output_aliasing_another_argument_is_not_written():
    adapter = make_adapter()
    adapter.multiplier = 1.0
    residual = torch.randn(TOKENS, OUT_FEATURES)
    before = residual.clone()
    x = torch.randn(TOKENS, IN_FEATURES)
    with torch.no_grad():
        adapter.bypass_forward(lambda value, *, out: out, x, out=residual)
    assert torch.equal(residual, before)


def test_base_output_needing_grad_is_not_written():
    adapter = make_adapter()
    adapter.multiplier = 1.0
    base = torch.randn(TOKENS, OUT_FEATURES, requires_grad=True)
    x = torch.randn(TOKENS, IN_FEATURES)
    with torch.no_grad():
        adapter.bypass_forward(lambda value: base, x)
    assert base._version == 0


def test_leading_shape_mismatch_is_not_written():
    adapter = make_adapter()
    adapter.multiplier = 1.0
    x = torch.randn(2, TOKENS, IN_FEATURES)
    base = torch.randn(TOKENS, 2, OUT_FEATURES)
    before = base.clone()
    with torch.no_grad(), pytest.raises(RuntimeError):
        # The generic path refuses to broadcast these; the in-place path must
        # not silently add the delta to the wrong rows instead.
        adapter.bypass_forward(lambda value: base, x)
    assert torch.equal(base, before)
