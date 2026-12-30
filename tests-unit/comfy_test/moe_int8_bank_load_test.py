import json
import types

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops as ops  # noqa: E402


def _comfy_quant(format_name):
    return torch.tensor(list(json.dumps({"format": format_name}).encode("utf-8")), dtype=torch.uint8)


class _FakeQuantizedTensor(torch.Tensor):
    @staticmethod
    def __new__(cls, qdata, layout_type, params):
        return qdata.as_subclass(cls)


def _int8_bank_state_dict(num_experts, out_features, in_features, weight, weight_scale):
    layer_conf = torch.tensor(
        list(json.dumps({"format": "int8_tensorwise"}).encode("utf-8")), dtype=torch.uint8
    )
    return {"weight": weight, "weight_scale": weight_scale, "comfy_quant": layer_conf}


@pytest.mark.parametrize("num_experts,out_features,in_features", [(4, 16, 8), (4, 1, 8)])
def test_moe_int8_bank_round_trip_keeps_2d_orig_shape(monkeypatch, num_experts, out_features, in_features):
    monkeypatch.setattr(ops, "QuantizedTensor", _FakeQuantizedTensor)
    monkeypatch.setattr(
        ops,
        "get_layout_class",
        lambda layout_type: types.SimpleNamespace(Params=lambda **kw: types.SimpleNamespace(**kw)),
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, False, [])

    # First load: 3D per-expert bank with 3D scales, as produced by the checkpoint format.
    fresh = mpo.MoEExperts(num_experts, in_features, out_features, bias=False)
    fresh_sd = _int8_bank_state_dict(
        num_experts,
        out_features,
        in_features,
        torch.zeros((num_experts, out_features, in_features), dtype=torch.int8),
        torch.ones((num_experts, out_features, 1), dtype=torch.float32),
    )
    fresh.load_state_dict(fresh_sd, strict=False)

    # Round-trip: the flattened 2D bank and 2D scales as saved by state_dict().
    round_trip = mpo.MoEExperts(num_experts, in_features, out_features, bias=False)
    round_trip_sd = _int8_bank_state_dict(
        num_experts,
        out_features,
        in_features,
        torch.zeros((num_experts * out_features, in_features), dtype=torch.int8),
        torch.ones((num_experts * out_features, 1), dtype=torch.float32),
    )
    round_trip.load_state_dict(round_trip_sd, strict=False)

    expected_shape = (num_experts * out_features, in_features)
    assert fresh._orig_shape == expected_shape
    assert round_trip._orig_shape == expected_shape
    assert tuple(fresh.weight.shape) == expected_shape
    assert tuple(round_trip.weight.shape) == expected_shape


@pytest.mark.parametrize("out_features", [8, 2])
@pytest.mark.parametrize("scale_shape", [(2,), (2, 1)])
def test_moe_int8_per_expert_scale_keeps_3d_bank(out_features, scale_shape):
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, False, [])
    num_experts, in_features = 2, 4
    experts = mpo.MoEExperts(num_experts, in_features, out_features, bias=False)
    weight = ((torch.arange(num_experts * out_features * in_features) % 7) - 3).to(torch.int8)
    weight = weight.view(num_experts, out_features, in_features)
    scale = torch.tensor([0.5, 0.25], dtype=torch.float32).view(scale_shape)

    experts.load_state_dict(
        {"weight": weight, "weight_scale": scale, "comfy_quant": _comfy_quant("int8_tensorwise")},
        strict=False,
    )

    assert experts._orig_shape == (num_experts, out_features, in_features)
    assert tuple(experts.weight._qdata.shape) == (num_experts, out_features, in_features)
    for i in range(num_experts):
        dequantized = experts.expert_weight(i).dequantize()
        expected = weight[i].to(torch.bfloat16) * scale[i].item()
        assert torch.equal(dequantized, expected)


def test_moe_int8_per_expert_scale_after_shared_scale_restores_3d_orig_shape():
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, False, [])
    num_experts, out_features, in_features = 2, 8, 4
    experts = mpo.MoEExperts(num_experts, in_features, out_features, bias=False)
    weight = torch.zeros((num_experts, out_features, in_features), dtype=torch.int8)

    experts.load_state_dict(
        {"weight": weight, "weight_scale": torch.tensor(0.5), "comfy_quant": _comfy_quant("int8_tensorwise")},
        strict=False,
    )
    assert experts._orig_shape == (num_experts * out_features, in_features)

    experts.load_state_dict(
        {"weight": weight, "weight_scale": torch.ones((num_experts, 1)), "comfy_quant": _comfy_quant("int8_tensorwise")},
        strict=False,
    )
    assert experts._orig_shape == (num_experts, out_features, in_features)
    assert tuple(experts.weight._qdata.shape) == (num_experts, out_features, in_features)


def test_moe_grouped_int8_channel_scales_accept_2d_bank():
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, False, [])
    num_experts, out_features, in_features, group_size = 2, 4, 256, 16
    experts = mpo.MoEExperts(num_experts, in_features, out_features, bias=False)
    weight = torch.randint(-8, 8, (num_experts, out_features, in_features // 2), dtype=torch.int8)
    s_rel = torch.full((num_experts, out_features, in_features // group_size), 0.25, dtype=torch.float32)
    s_channel = torch.full((num_experts, out_features), 0.5, dtype=torch.float32)

    experts.load_state_dict(
        {
            "weight": weight,
            "weight_s_rel": s_rel,
            "weight_s_channel": s_channel,
            "comfy_quant": _comfy_quant("asym_w4a8_int8"),
        },
        strict=False,
    )

    assert experts._orig_shape == (num_experts * out_features, in_features)
    assert tuple(experts.weight._qdata.shape) == (num_experts * out_features, in_features // 2)
    assert tuple(experts.weight._params.s_channel.shape) == (num_experts * out_features,)
    for i in range(num_experts):
        assert tuple(experts.expert_weight(i).dequantize().shape) == (out_features, in_features)
