from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402
import comfy.utils  # noqa: E402
from comfy.ldm.qwen_image21.model import TextProjection  # noqa: E402


@pytest.mark.parametrize("factory", [
    comfy.ops.disable_weight_init, comfy.ops.manual_cast, comfy.ops.mixed_precision_ops(),
])
@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("input_dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("shape", [(64,), (4, 8)])
def test_centered_rmsnorm_matches_fp32_reference(factory, weight_dtype, input_dtype, shape):
    torch.manual_seed(18589)
    norm = factory.CenteredRMSNorm(shape, eps=1e-5, dtype=weight_dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.randn_like(norm.weight) * 0.1)
    x = torch.randn(2, 3, *shape, dtype=input_dtype)
    original = norm.weight.detach().clone()
    expected = F.rms_norm(x.float(), shape, norm.weight.float() + 1, norm.eps).to(input_dtype)
    assert torch.equal(norm(x), expected)
    assert torch.equal(norm.weight, original)
    assert set(norm.state_dict()) == {"weight"}


@pytest.mark.parametrize("factory", [comfy.ops.disable_weight_init, comfy.ops.manual_cast])
def test_centered_rmsnorm_casts_in_fp32_and_releases_weights(monkeypatch, factory):
    norm = factory.CenteredRMSNorm(32, eps=1e-6, dtype=torch.bfloat16)
    with torch.no_grad():
        norm.weight.fill_(0.001)
    x = torch.randn(1, 3, 32, dtype=torch.bfloat16)
    events = []
    cast_weight = norm.cast_weight

    @contextmanager
    def cast(input):
        events.append(("cast", input.dtype, input.device))
        try:
            with cast_weight(input) as values:
                yield values
        finally:
            events.append("release")

    monkeypatch.setattr(norm, "cast_weight", cast)

    def transform(weight):
        assert weight.dtype == torch.float32
        return weight * 2

    monkeypatch.setattr(norm, "weight_function", [transform])
    expected = F.rms_norm(x.float(), (32,), norm.weight.float() * 2 + 1, norm.eps).to(x.dtype)
    assert torch.equal(norm(x), expected)
    assert events == [("cast", torch.float32, x.device), "release"]
    events.clear()
    with pytest.raises(RuntimeError):
        norm(torch.empty(1, 31, dtype=x.dtype))
    assert events == [("cast", torch.float32, x.device), "release"]


@pytest.mark.parametrize("factory", [comfy.ops.disable_weight_init, comfy.ops.manual_cast])
def test_centered_rmsnorm_without_affine(factory):
    norm = factory.CenteredRMSNorm(32, eps=1e-5, elementwise_affine=False)
    x = torch.randn(2, 3, 32, dtype=torch.bfloat16)
    expected = F.rms_norm(x.float(), (32,), eps=norm.eps).to(x.dtype)
    assert torch.equal(norm(x), expected)
    assert not norm.state_dict()


def test_centered_rmsnorm_preserves_gradients():
    torch.manual_seed(18589)
    norm = comfy.ops.manual_cast.CenteredRMSNorm(32, eps=1e-5)
    with torch.no_grad():
        norm.weight.normal_(0, 0.1)
    x = torch.randn(2, 3, 32, requires_grad=True)
    ref_x = x.detach().clone().requires_grad_()
    ref_weight = norm.weight.detach().clone().requires_grad_()
    actual = norm(x)
    expected = F.rms_norm(ref_x, (32,), ref_weight + 1, norm.eps)
    assert torch.equal(actual, expected)
    actual.square().sum().backward()
    expected.square().sum().backward()
    assert torch.equal(x.grad, ref_x.grad)
    assert torch.equal(norm.weight.grad, ref_weight.grad)


@pytest.mark.parametrize("factory", [comfy.ops.disable_weight_init, comfy.ops.manual_cast])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_centered_rmsnorm_reflects_weight_updates(factory, dtype):
    norm = factory.CenteredRMSNorm(64, eps=1e-5, dtype=dtype)
    x = torch.randn(1, 3, 64, dtype=torch.bfloat16)

    def check():
        expected = F.rms_norm(x.float(), (64,), norm.weight.float() + 1, norm.eps).to(x.dtype)
        assert torch.equal(norm(x), expected)

    with torch.no_grad():
        norm.weight.uniform_(-0.15, 0.15)
        check()
        norm.weight.add_(0.25)
        check()
        comfy.utils.copy_to_param(norm, "weight", torch.full_like(norm.weight, 0.75))
        check()
        norm.load_state_dict({"weight": torch.zeros_like(norm.weight)})
        check()
        with torch.inference_mode():
            weight = torch.full_like(norm.weight, 0.5)
        norm.weight = torch.nn.Parameter(weight, requires_grad=False)
        check()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen_image_text_projection_preserves_centered_norm(dtype):
    projection = TextProjection(8, 16, eps=1e-6, dtype=dtype, operations=comfy.ops.manual_cast)
    with torch.no_grad():
        for parameter in projection.parameters():
            parameter.normal_(0, 0.1)
    assert type(projection.text_norm) is comfy.ops.manual_cast.CenteredRMSNorm
    x = torch.randn(2, 3, 8, dtype=dtype)
    normalized = F.rms_norm(x.float(), (8,), projection.text_norm.weight.float() + 1, 1e-6).to(dtype)
    expected = projection.out_layer(F.gelu(projection.in_layer(normalized), approximate="tanh"))
    assert torch.equal(projection(x), expected)
