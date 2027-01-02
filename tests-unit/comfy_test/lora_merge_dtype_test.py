import pytest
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


def _patch_quantized(monkeypatch, merge_dtype, device_to):
    torch.manual_seed(0)
    weight = QuantizedTensor.from_float(torch.randn(64, 64), "TensorWiseINT8Layout")
    model = torch.nn.Module()
    model.layer = QuantLinear(weight)
    lora_up, lora_down = torch.randn(64, 4) * 1e-3, torch.randn(4, 64) * 1e-3
    patch = (1.0, comfy.weight_adapter.lora.LoRAAdapter(set(), (lora_up, lora_down, None, None, None, None)), 1.0, None, None)
    patcher = comfy.model_patcher.ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))
    patcher.patches = {"layer.weight": [patch]}

    seen, asked = [], []
    calculate_weight = comfy.lora.calculate_weight

    def record(patches, weight, key, *args, **kwargs):
        seen.append(weight.dtype)
        return calculate_weight(patches, weight, key, *args, **kwargs)

    def merge_dtype_for(device):
        asked.append(device)
        return merge_dtype

    monkeypatch.setattr(comfy.lora, "calculate_weight", record)
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: torch.bfloat16)
    monkeypatch.setattr(comfy.model_management, "lora_merge_dtype", merge_dtype_for)
    patcher.patch_weight_to_device("layer.weight", device_to=device_to)
    return seen, asked, model.layer.weight


@pytest.mark.parametrize("device_to", [torch.device("cpu"), None], ids=["device", "no_device"])
@pytest.mark.parametrize("merge_dtype, expected_dtype", [(None, torch.bfloat16), (torch.float32, torch.float32)], ids=["default", "fp32"])
def test_quantized_weight_merge_dtype(monkeypatch, device_to, merge_dtype, expected_dtype):
    # With device_to=None the merge dtype must come from the weight's own device (cpu), not None.
    seen, asked, weight = _patch_quantized(monkeypatch, merge_dtype, device_to)
    assert asked == [torch.device("cpu")]
    assert seen == [expected_dtype]
    assert isinstance(weight, QuantizedTensor)
