from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import memory_management, ops
from comfy.model_patcher import LowVramPatch, ModelPatcher, ModelPatcherDynamic
import comfy_aimdo.host_buffer
from comfy.quant_ops import QuantizedTensor
from comfy.weight_adapter.lora import LoRAAdapter


def test_dynamic_patch_accumulates_before_rounding():
    cpu = torch.device("cpu")
    layer = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    layer.weight.data.fill_(1)
    model = torch.nn.Sequential(layer)
    key = "0.weight"
    static = ModelPatcher(model, cpu, cpu)
    # Each rank-one update is below half an ulp at 1 in bf16; together they exceed it.
    up, down = torch.full((16, 1), 0.003), torch.ones(1, 16)
    adapter = LoRAAdapter(set(), (up, down, None, None, None, None))
    for _ in range(2):
        static.add_patches({key: adapter})
    reference = static.patch_weight_to_device(key, device_to=cpu, return_weight=True)
    assert torch.all(reference > 1)
    geom = [layer.weight, None]
    buf = torch.zeros(memory_management.vram_aligned_size(geom), dtype=torch.uint8)
    memory_management.interpret_gathered_like(geom, buf)[0].copy_(layer.weight.detach())
    module = SimpleNamespace(weight_lowvram_function=LowVramPatch(key, static.patches),
                             seed_key="0", _prefetch=dict(resident=False, needs_cast=False,
                                                         xfer_dest=buf, cast_geometry=geom, signature=1))
    first, _ = ops.resolve_cast_module_with_vbar(module, torch.bfloat16, cpu, torch.bfloat16, None, False)
    warm, _ = ops.resolve_cast_module_with_vbar(module, torch.bfloat16, cpu, torch.bfloat16, None, False)
    assert torch.equal(first, reference), "dynamic patch discarded sub-ulp updates"
    assert first.dtype == warm.dtype == reference.dtype
    assert torch.equal(warm, reference)


@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.float16])
def test_dynamic_convrot_uses_static_rounding_seed_and_dtype(monkeypatch, compute_dtype):
    cpu = torch.device("cpu")
    monkeypatch.setitem(ops.comfy.model_management.LORA_COMPUTE_DTYPES, cpu, compute_dtype)
    gen = torch.Generator().manual_seed(0)
    logical_dtype = torch.bfloat16
    layer = ops.mixed_precision_ops(compute_dtype=logical_dtype).Linear(256, 64, bias=False, device=cpu)
    layer.layout_type = "TensorWiseINT8Layout"
    quant = QuantizedTensor.from_float((torch.randn(64, 256, generator=gen) * .02).to(logical_dtype),
                                       layer.layout_type, per_channel=True, convrot=True)
    layer.weight = torch.nn.Parameter(quant, requires_grad=False)
    key = "0.weight"
    patcher = ModelPatcher(torch.nn.Sequential(layer), cpu, cpu)
    adapter = LoRAAdapter(set(), (torch.randn(64, 8, generator=gen) * .004, torch.randn(8, 256, generator=gen) * .004,
                                  None, None, None, None))
    patcher.add_patches({key: adapter})
    reference = patcher.patch_weight_to_device(key, device_to=cpu, return_weight=True)
    geom = [quant, None]
    storage = torch.zeros(memory_management.vram_aligned_size(geom), dtype=torch.uint8)
    memory_management.interpret_gathered_like(geom, storage)[0].copy_(quant)
    # Exercise callback installation without allocating pinned host memory on CPU.
    monkeypatch.setattr(comfy_aimdo.host_buffer, "HostBuffer", MagicMock())
    dynamic = object.__new__(ModelPatcherDynamic)
    ModelPatcherDynamic.__init__(dynamic, patcher.model, cpu, cpu)
    dynamic.add_patches({key: adapter})
    dynamic.load(device_to=cpu)
    layer._prefetch = dict(resident=False, needs_cast=False, xfer_dest=storage, cast_geometry=geom, signature=1)
    for _ in range(2):
        out, _ = ops.resolve_cast_module_with_vbar(layer, logical_dtype, cpu, logical_dtype, None, True)
        assert out.dtype == reference.dtype
        different_codes = (out._qdata != reference._qdata).sum().item()
        assert different_codes == 0, f"{different_codes}/{reference.numel()} ConvRot codes differ"
        assert torch.equal(out._params.scale, reference._params.scale)
