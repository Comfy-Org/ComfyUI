import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.ops  # noqa: E402

CUDA_ONLY_FORMATS = {"nvfp4", "mxfp8", "float8_e4m3fn", "float8_e5m2"}


@pytest.mark.parametrize("int8_supported", [True, False])
def test_disabled_quant_formats_cpu_device_skips_cuda_checks(monkeypatch, int8_supported):
    def fail(device=None):
        raise ValueError("Expected a cuda device, but got: cpu")

    for name in ("supports_nvfp4_compute", "supports_mxfp8_compute", "supports_fp8_compute"):
        monkeypatch.setattr(comfy.model_management, name, fail)
    monkeypatch.setattr(comfy.model_management, "supports_int8_compute", lambda device=None: int8_supported)

    int8_formats = {"int8_tensorwise", "convrot_w4a4"} | set(comfy.ops._GROUPED_INT8_FORMATS)
    disabled = comfy.ops.get_disabled_quant_formats(torch.device("cpu"))
    assert CUDA_ONLY_FORMATS <= disabled
    if int8_supported:
        assert not int8_formats & disabled
    else:
        assert int8_formats <= disabled
