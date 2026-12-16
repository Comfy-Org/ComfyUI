import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.lora  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.weight_adapter.lora  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402


def test_lora_merge_dtype_only_set_on_mps():
    assert comfy.model_management.lora_merge_dtype(torch.device("mps")) is torch.float32
    assert comfy.model_management.lora_merge_dtype(torch.device("cpu")) is None
    assert comfy.model_management.lora_merge_dtype(torch.device("cuda")) is None
    assert comfy.model_management.lora_merge_dtype(None) is None


class QuantLinear(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def convert_weight(self, weight, inplace=False, **kwargs):
        return weight.dequantize() if isinstance(weight, QuantizedTensor) else weight

    def set_weight(self, weight, inplace_update=False, seed=None, return_weight=False, **kwargs):
        weight = self.weight.requantize_from_float(weight, scale="recalculate", stochastic_rounding=seed)
        if return_weight:
            return weight
        self.weight = torch.nn.Parameter(weight, requires_grad=False)


def _patch_quantized(monkeypatch, merge_dtype):
    torch.manual_seed(0)
    weight = QuantizedTensor.from_float(torch.randn(64, 64), "TensorWiseINT8Layout")
    model = torch.nn.Module()
    model.layer = QuantLinear(weight)
    lora_up, lora_down = torch.randn(64, 4) * 1e-3, torch.randn(4, 64) * 1e-3
    patch = (1.0, comfy.weight_adapter.lora.LoRAAdapter(set(), (lora_up, lora_down, None, None, None, None)), 1.0, None, None)
    patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    patcher.patches = {"layer.weight": [patch]}

    seen = []
    calculate_weight = comfy.lora.calculate_weight

    def record(patches, weight, key, *args, **kwargs):
        seen.append(weight.dtype)
        return calculate_weight(patches, weight, key, *args, **kwargs)

    monkeypatch.setattr(comfy.lora, "calculate_weight", record)
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: torch.bfloat16)
    monkeypatch.setattr(comfy.model_management, "lora_merge_dtype", lambda device: merge_dtype)
    patcher.patch_weight_to_device("layer.weight", device_to=torch.device("cpu"))
    return seen, model.layer.weight


def test_quantized_weight_merges_in_lora_compute_dtype_by_default(monkeypatch):
    seen, weight = _patch_quantized(monkeypatch, None)
    assert seen == [torch.bfloat16]
    assert isinstance(weight, QuantizedTensor)


def test_quantized_weight_merges_in_lora_merge_dtype(monkeypatch):
    seen, weight = _patch_quantized(monkeypatch, torch.float32)
    assert seen == [torch.float32]
    assert isinstance(weight, QuantizedTensor)


def _patch_quantized_without_device(monkeypatch, weight_device_is_mps):
    # device_to=None keeps the weight on its own device, so the merge dtype must come from that device.
    seen = []
    real_merge_dtype = comfy.model_management.lora_merge_dtype

    def merge_dtype(device):
        seen.append(device)
        # Pretend the weight's device is MPS without needing an Apple GPU.
        return torch.float32 if weight_device_is_mps and device is not None and device.type == "cpu" else real_merge_dtype(device)

    monkeypatch.setattr(comfy.model_management, "lora_merge_dtype", merge_dtype)
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: torch.bfloat16)
    torch.manual_seed(0)
    weight = QuantizedTensor.from_float(torch.randn(64, 64), "TensorWiseINT8Layout")
    model = torch.nn.Module()
    model.layer = QuantLinear(weight)
    lora_up, lora_down = torch.randn(64, 4) * 1e-3, torch.randn(4, 64) * 1e-3
    patch = (1.0, comfy.weight_adapter.lora.LoRAAdapter(set(), (lora_up, lora_down, None, None, None, None)), 1.0, None, None)
    patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    patcher.patches = {"layer.weight": [patch]}

    merge_dtypes = []
    calculate_weight = comfy.lora.calculate_weight

    def record(patches, weight, key, *args, **kwargs):
        merge_dtypes.append(weight.dtype)
        return calculate_weight(patches, weight, key, *args, **kwargs)

    monkeypatch.setattr(comfy.lora, "calculate_weight", record)
    patcher.patch_weight_to_device("layer.weight", device_to=None)
    return seen, merge_dtypes, model.layer.weight


def test_no_device_merge_uses_weight_device(monkeypatch):
    seen, merge_dtypes, weight = _patch_quantized_without_device(monkeypatch, weight_device_is_mps=True)
    assert seen == [torch.device("cpu")]
    assert merge_dtypes == [torch.float32]
    assert isinstance(weight, QuantizedTensor)


def test_no_device_merge_unchanged_off_mps(monkeypatch):
    seen, merge_dtypes, weight = _patch_quantized_without_device(monkeypatch, weight_device_is_mps=False)
    assert seen == [torch.device("cpu")]
    assert merge_dtypes == [torch.bfloat16]
    assert isinstance(weight, QuantizedTensor)
