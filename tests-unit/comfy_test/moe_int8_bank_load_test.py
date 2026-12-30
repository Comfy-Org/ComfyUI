import json
import types

import pytest
import torch

import comfy.ops as ops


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
