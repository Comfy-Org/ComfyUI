import dataclasses

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402
from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_activation  # noqa: E402

ROWS, IN_FEATURES, OUT_FEATURES, GROUP_SIZE = 96, 1024, 640, 256

requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an MPS device")


def _convrot_linear(device, dtype=torch.bfloat16):
    ops = comfy.ops.mixed_precision_ops(compute_dtype=dtype, disabled=comfy.ops._INT8_COMPUTE_FORMATS)
    linear = ops.Linear(IN_FEATURES, OUT_FEATURES)
    weight = QuantizedTensor.from_float(torch.randn(OUT_FEATURES, IN_FEATURES) * 0.02, "TensorWiseINT8Layout", per_channel=True, convrot=True, convrot_groupsize=GROUP_SIZE)
    linear.weight = torch.nn.Parameter(weight.to(device), requires_grad=False)
    linear.bias = torch.nn.Parameter((torch.randn(OUT_FEATURES) * 0.1).to(device=device, dtype=dtype), requires_grad=False)
    linear.quant_format = "int8_tensorwise"
    linear.layout_type = "TensorWiseINT8Layout"
    # What loading does for a format the device has no native matmul for.
    linear._full_precision_mm = True
    return linear


def _activation(device, dtype=torch.bfloat16):
    x = torch.randn(ROWS, IN_FEATURES)
    x[:, torch.randperm(IN_FEATURES)[:8]] *= 40
    return x.to(device=device, dtype=dtype)


def _replace_params(linear, **changes):
    weight = linear.weight
    linear.weight = torch.nn.Parameter(QuantizedTensor(weight._qdata, weight._layout_cls, dataclasses.replace(weight._params, **changes)), requires_grad=False)


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.delenv("COMFY_MPS_INT8_ROTATE_ACT", raising=False)
    monkeypatch.setattr(args, "disable_mps_int8_rotate_act", False)


@pytest.fixture
def any_device(enabled, monkeypatch):
    # Lets the eligibility checks behind the device gate run without an MPS device.
    monkeypatch.setattr(comfy.ops, "mps_int8_rotate_act_enabled", lambda device: True)


@pytest.mark.parametrize("device", ["cpu", "cuda", "xpu"])
def test_gate_is_off_for_other_devices(enabled, device):
    assert comfy.ops.mps_int8_rotate_act_enabled(torch.device(device)) is False


def test_gate_is_on_by_default_for_mps(enabled):
    assert comfy.ops.mps_int8_rotate_act_enabled(torch.device("mps")) is True


@pytest.mark.parametrize("value", ["0", "false", "OFF", " no "])
def test_gate_env_opt_out(enabled, monkeypatch, value):
    monkeypatch.setenv("COMFY_MPS_INT8_ROTATE_ACT", value)
    assert comfy.ops.mps_int8_rotate_act_enabled(torch.device("mps")) is False


def test_gate_env_other_values_keep_default(enabled, monkeypatch):
    monkeypatch.setenv("COMFY_MPS_INT8_ROTATE_ACT", "1")
    assert comfy.ops.mps_int8_rotate_act_enabled(torch.device("mps")) is True


def test_gate_flag_opt_out(enabled, monkeypatch):
    monkeypatch.setattr(args, "disable_mps_int8_rotate_act", True)
    assert comfy.ops.mps_int8_rotate_act_enabled(torch.device("mps")) is False


def test_eligible_layer_matches_float_reference(any_device):
    torch.manual_seed(0)
    linear = _convrot_linear("cpu", torch.float32)
    x = _activation("cpu", torch.float32)
    out = comfy.ops._mps_int8_rotate_act_linear(linear, x)
    expected = torch.nn.functional.linear(x, linear.weight.dequantize(), linear.bias)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def _lora(linear):
    linear.weight_function = [lambda weight: weight]


def _bias_patch(linear):
    linear.bias_function = [lambda bias: bias]


def _force_cast(linear):
    linear.comfy_force_cast_weights = True


def _other_format(linear):
    linear.quant_format = "asym_w4a8_int8"


def _float_weight(linear):
    linear.weight = torch.nn.Parameter(linear.weight.dequantize(), requires_grad=False)


def _other_layout(linear):
    weight = linear.weight
    linear.weight = torch.nn.Parameter(QuantizedTensor(weight._qdata, "AsymW4A8Int8Layout", weight._params), requires_grad=False)


@pytest.mark.parametrize("change", [
    _lora,
    _bias_patch,
    _force_cast,
    _other_format,
    _float_weight,
    _other_layout,
    lambda linear: _replace_params(linear, convrot=False),
    lambda linear: _replace_params(linear, transposed=True),
    lambda linear: _replace_params(linear, tiled=True),
    lambda linear: _replace_params(linear, convrot_groupsize=4096),
], ids=["weight_function", "bias_function", "force_cast_weights", "quant_format", "float_weight", "layout", "no_convrot", "transposed", "tiled", "group_size"])
def test_ineligible_layer_falls_through(any_device, change):
    torch.manual_seed(0)
    linear = _convrot_linear("cpu", torch.float32)
    x = _activation("cpu", torch.float32)
    assert comfy.ops._mps_int8_rotate_act_linear(linear, x) is not None
    change(linear)
    assert comfy.ops._mps_int8_rotate_act_linear(linear, x) is None


def test_quantized_input_falls_through(any_device):
    torch.manual_seed(0)
    linear = _convrot_linear("cpu", torch.float32)
    x = QuantizedTensor.from_float(_activation("cpu", torch.float32), "TensorWiseINT8Layout")
    assert comfy.ops._mps_int8_rotate_act_linear(linear, x) is None


def test_cpu_forward_takes_the_stock_path(enabled, monkeypatch):
    torch.manual_seed(0)
    linear = _convrot_linear("cpu")
    x = _activation("cpu")
    assert comfy.ops._mps_int8_rotate_act_linear(linear, x) is None

    def unreachable(*args, **kwargs):
        raise AssertionError("activation rotation ran off MPS")

    monkeypatch.setattr(comfy.ops, "_rotate_activation", unreachable)
    out = linear(x)
    expected = torch.nn.functional.linear(x, linear.weight.to(dtype=x.dtype).dequantize(), linear.bias)
    assert torch.equal(out, expected)
    monkeypatch.setenv("COMFY_MPS_INT8_ROTATE_ACT", "0")
    assert torch.equal(linear(x), out)


@requires_mps
def test_weight_on_other_device_falls_through(enabled):
    torch.manual_seed(0)
    linear = _convrot_linear("cpu")
    assert comfy.ops._mps_int8_rotate_act_linear(linear, _activation("mps")) is None


def _rel_l2(out, reference):
    out = out.cpu().double()
    return float((out - reference).norm() / reference.norm())


@requires_mps
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mps_forward_matches_stock_path(enabled, monkeypatch, seed):
    torch.manual_seed(seed)
    linear = _convrot_linear("mps")
    x = _activation("mps")
    weight = linear.weight
    scale = weight._params.scale

    rotated = _rotate_activation(x.cpu().double(), _build_hadamard(GROUP_SIZE, dtype=torch.float64), GROUP_SIZE)
    reference = rotated @ (weight._qdata.cpu().double() * scale.cpu().double().reshape(-1, 1)).T + linear.bias.detach().cpu().double()

    out = linear(x)
    assert out.dtype == x.dtype and out.shape == (ROWS, OUT_FEATURES)
    assert torch.equal(out, comfy.ops._mps_int8_rotate_act_linear(linear, x))

    monkeypatch.setenv("COMFY_MPS_INT8_ROTATE_ACT", "0")
    stock = linear(x)
    assert stock.dtype == out.dtype

    # Same rotation, but with the scale rounded to the compute dtype before the multiply.
    h = _build_hadamard(GROUP_SIZE, device=x.device, dtype=x.dtype)
    compute_dtype_scale = torch.nn.functional.linear(_rotate_activation(x, h, GROUP_SIZE), weight._qdata.to(x.dtype) * scale.to(x.dtype).reshape(-1, 1), linear.bias)

    err, stock_err, compute_dtype_scale_err = _rel_l2(out, reference), _rel_l2(stock, reference), _rel_l2(compute_dtype_scale, reference)
    assert _rel_l2(out, stock.cpu().double()) < 0.01
    assert err < 0.006
    assert err <= 1.5 * stock_err
    assert err < compute_dtype_scale_err
