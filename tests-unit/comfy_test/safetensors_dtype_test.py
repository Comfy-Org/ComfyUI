import json
import struct

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.utils  # noqa: E402

aimdo_control = pytest.importorskip("comfy_aimdo.control")
if aimdo_control.lib is None and not aimdo_control.init():
    pytest.skip("comfy-aimdo is not available", allow_module_level=True)


def _write_raw(path, dtype, shape, data):
    header = json.dumps({"w": {"dtype": dtype, "shape": shape, "data_offsets": [0, len(data)]}}).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)) + header + data)
    return str(path)


@pytest.mark.skipif(not hasattr(torch, "float8_e8m0fnu"), reason="torch has no float8_e8m0fnu")
def test_load_safetensors_float8_e8m0(tmp_path):
    # Written by hand: older safetensors writers (>=0.4.2 is allowed) cannot serialize float8_e8m0fnu.
    expected = torch.tensor([[0.5, 1.0], [2.0, 4.0]]).to(torch.float8_e8m0fnu)
    data = bytes(expected.view(torch.uint8).flatten().tolist())
    sd, _ = comfy.utils.load_safetensors(_write_raw(tmp_path / "e8m0.safetensors", "F8_E8M0", [2, 2], data))
    assert sd["w"].dtype == torch.float8_e8m0fnu
    assert torch.equal(sd["w"].view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.skipif(not hasattr(torch, "float4_e2m1fn_x2"), reason="torch has no float4_e2m1fn_x2")
def test_load_safetensors_float4_packed_shape(tmp_path):
    data = bytes(range(8))
    sd, _ = comfy.utils.load_safetensors(_write_raw(tmp_path / "f4.safetensors", "F4", [4, 4], data))
    assert sd["w"].dtype == torch.float4_e2m1fn_x2
    assert tuple(sd["w"].shape) == (4, 2)
    assert bytes(sd["w"].view(torch.uint8).flatten().tolist()) == data

    with pytest.raises(ValueError):
        comfy.utils.load_safetensors(_write_raw(tmp_path / "f4_odd.safetensors", "F4", [3], bytes(2)))


def test_load_safetensors_unknown_dtype_is_value_error(tmp_path):
    with pytest.raises(ValueError, match="F6_E2M3"):
        comfy.utils.load_safetensors(_write_raw(tmp_path / "f6.safetensors", "F6_E2M3", [4], bytes(3)))
