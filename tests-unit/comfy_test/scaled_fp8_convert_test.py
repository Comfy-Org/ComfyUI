import json

import torch

import comfy.utils


def _comfy_quant(sd, layer):
    return json.loads(bytes(sd["{}.comfy_quant".format(layer)].tolist()).decode("utf-8"))


def _legacy_scaled_fp8_sd(marker_dtype, weight_dtype):
    w = torch.randn(8, 16)
    scale = w.abs().max() / torch.finfo(weight_dtype).max
    return {
        "scaled_fp8": torch.empty(0, dtype=marker_dtype),
        "l.weight": (w / scale).to(weight_dtype),
        "l.scale_weight": scale.reshape(1),
        "l.bias": torch.zeros(8),
    }


def test_scaled_fp8_e4m3fn_marker_keeps_e4m3fn_format():
    sd = _legacy_scaled_fp8_sd(torch.float8_e4m3fn, torch.float8_e4m3fn)
    out, _ = comfy.utils.convert_old_quants(sd, "")
    assert _comfy_quant(out, "l")["format"] == "float8_e4m3fn"


def test_scaled_fp8_float32_marker_defaults_to_e4m3fn():
    sd = _legacy_scaled_fp8_sd(torch.float32, torch.float8_e4m3fn)
    out, _ = comfy.utils.convert_old_quants(sd, "")
    assert _comfy_quant(out, "l")["format"] == "float8_e4m3fn"


def test_scaled_fp8_e5m2_marker_uses_e5m2_format():
    sd = _legacy_scaled_fp8_sd(torch.float8_e5m2, torch.float8_e5m2)
    out, _ = comfy.utils.convert_old_quants(sd, "")
    conf = _comfy_quant(out, "l")
    assert conf["format"] == "float8_e5m2"
    assert out["l.weight"].dtype == torch.float8_e5m2
