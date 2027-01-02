import types

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops as ops  # noqa: E402


@pytest.mark.parametrize("input_shape", [(2, 16), (2, 3, 16)])
def test_fp8_linear_does_not_mutate_input(monkeypatch, input_shape):
    # Real float8 storage tensor on CPU; no CUDA kernel is executed.
    weight = torch.ones((8, 16), dtype=torch.float8_e4m3fn)
    dummy_module = types.SimpleNamespace(weight=weight)

    class FakeCastContext:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return (weight, None)

        def __exit__(self, *args):
            return None

    # Avoid depending on GPU kernels for QuantizedTensor linear dispatch.
    monkeypatch.setattr(ops, "CastBiasWeightContext", FakeCastContext)
    monkeypatch.setattr(
        ops.comfy.memory_management,
        "tensors_to_geometries",
        lambda ts: [types.SimpleNamespace(dtype=t.dtype) for t in ts],
    )
    monkeypatch.setattr(
        ops.comfy.model_management,
        "lora_compute_dtype",
        lambda device: torch.float32,
    )
    monkeypatch.setattr(ops, "QuantizedTensor", lambda data, layout, params: (data, params))
    monkeypatch.setattr(
        ops,
        "TensorCoreFP8Layout",
        types.SimpleNamespace(Params=lambda **kw: kw),
    )

    def fake_linear(q_in, q_w, bias):
        # q_in is a (qdata, params) tuple in this test harness.
        return torch.zeros((q_in[0].shape[0], q_w[0].shape[0]), dtype=torch.bfloat16)

    monkeypatch.setattr(torch.nn.functional, "linear", fake_linear)

    # Values intentionally exceed the FP8 e4m3fn max of 448.
    x = torch.empty(input_shape, dtype=torch.bfloat16)
    for i in range(x.numel()):
        x.view(-1)[i] = -600.0 if i % 3 == 0 else (500.0 if i % 3 == 1 else 10.0)
    expected_input = x.clone()

    out = ops.fp8_linear(dummy_module, x)

    assert torch.equal(x, expected_input), "fp8_linear mutated the caller's input tensor in-place"
    expected_shape = (*input_shape[:-1], 8) if len(input_shape) == 3 else (input_shape[0], 8)
    assert tuple(out.shape) == expected_shape
