"""Regression test for the Flux 3 forward pass under training.

`Flux3._forward` fills a preallocated joint [image, references, text] sequence
with `torch.cat(..., out=x)`. `out=` has no autograd support, so with trainable
weights the forward raised "cat(): functions with out=... arguments don't
support automatic differentiation" before the first training step.

Run:  python -m pytest tests-unit/comfy_test/flux3_training_forward_test.py
"""
import torch

import comfy.model_management
import comfy.ops
from comfy.ldm.flux3.model import Flux3


def _make_model():
    # EmbedND's axes_dim sums to 128, so head_dim has to stay 128
    model = Flux3(hidden_size=128, num_heads=1, depth=1, depth_single_blocks=1, fused_qkv=False,
                  dtype=torch.float32, device=torch.device("cpu"), operations=comfy.ops.disable_weight_init)
    torch.manual_seed(0)
    for p in model.parameters():
        torch.nn.init.normal_(p, 0.0, 0.1)
    return model


def _inputs():
    torch.manual_seed(1)
    return torch.randn(1, 128, 4, 4), torch.tensor([0.6]), torch.randn(1, 5, 20480) * 0.05


def test_training_forward_keeps_the_autograd_graph(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "in_training", True)
    model = _make_model()
    x, timestep, context = _inputs()

    out = model(x, timestep, context=context)

    assert out.shape == x.shape
    assert out.grad_fn is not None


def test_inference_forward_keeps_the_preallocated_path(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    model = _make_model()
    # inference weights carry no gradients, so the out= path has nothing to differentiate
    for p in model.parameters():
        p.requires_grad_(False)
    x, timestep, context = _inputs()

    out = model(x, timestep, context=context)

    assert out.shape == x.shape
    assert out.grad_fn is None
    assert torch.isfinite(out).all()
