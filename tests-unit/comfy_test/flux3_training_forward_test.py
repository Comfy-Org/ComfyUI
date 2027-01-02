"""Regression tests for the Flux 3 forward and backward pass under training.

`Flux3._forward` fills a preallocated joint [image, references, text] sequence
with `torch.cat(..., out=x)`. `out=` has no autograd support, so with trainable
weights the forward raised "cat(): functions with out=... arguments don't
support automatic differentiation" before the first training step.

Past that point `Block.forward` wrote the gated residual into its own input
with an in-place `addcmul_`. Backward then either raised a version-mismatch
error or, with gradient checkpointing (the TrainLoraNode default), completed
with wrong gradients. The gradient test compares autograd with finite
differences taken on the inference path.

Run:  python -m pytest tests-unit/comfy_test/flux3_training_forward_test.py
"""
import pytest
import torch
import torch.utils.checkpoint as cp

import comfy.model_management
import comfy.ops
from comfy.ldm.flux3.model import Flux3


def _make_model(depth=1, depth_single_blocks=1, dtype=torch.float32):
    # EmbedND's axes_dim sums to 128, so head_dim has to stay 128
    model = Flux3(hidden_size=128, num_heads=1, depth=depth, depth_single_blocks=depth_single_blocks, fused_qkv=False,
                  dtype=dtype, device=torch.device("cpu"), operations=comfy.ops.disable_weight_init)
    torch.manual_seed(0)
    for p in model.parameters():
        torch.nn.init.normal_(p, 0.0, 0.1)
    return model


def _inputs(dtype=torch.float32):
    torch.manual_seed(1)
    return torch.randn(1, 128, 4, 4, dtype=dtype), torch.tensor([0.6], dtype=dtype), torch.randn(1, 5, 20480, dtype=dtype) * 0.05


def _checkpoint_blocks(model):
    """Wrap every block the way TrainLoraNode's gradient checkpointing does."""
    for block in list(model.content_mode_blocks["image"]) + list(model.txt_mode_blocks) + list(model.single_blocks):
        def checkpointed(*args, _forward=block.forward, **kwargs):
            return cp.checkpoint(lambda a, k: _forward(*a, **k), args, kwargs, use_reentrant=False)
        block.forward = checkpointed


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


# parameter groups stepped on their own, one per kind of block the gradient has to travel through
GRAD_CHECKED = ["single_blocks.2.mlp_in.weight", "content_mode_blocks.image.0.attn_out.weight",
                "txt_mode_blocks.1.v_proj.weight", "txt_in.weight"]


@pytest.mark.parametrize("checkpointed", [False, True], ids=["plain", "checkpointed"])
def test_training_gradients_match_finite_differences(monkeypatch, checkpointed):
    x, timestep, context = _inputs()
    torch.manual_seed(2)
    target = torch.randn_like(x)

    def loss(model):
        return ((model(x.clone(), timestep, context=context.clone()).double() - target.double()) ** 2).mean()

    monkeypatch.setattr(comfy.model_management, "in_training", True)
    model = _make_model(depth=2, depth_single_blocks=3)
    if checkpointed:
        _checkpoint_blocks(model)
    loss(model).backward()
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    assert set(GRAD_CHECKED) <= set(grads)

    # reference: the inference path on frozen weights, which involves no autograd
    monkeypatch.setattr(comfy.model_management, "in_training", False)
    reference = _make_model(depth=2, depth_single_blocks=3)
    for p in reference.parameters():
        p.requires_grad_(False)
    params = dict(reference.named_parameters())

    def shift(names, norm, amount):
        for name in names:
            params[name].add_(grads[name], alpha=amount / norm)

    # Stepping along the gradient itself gives the largest signal float32 allows: the central
    # difference of the loss has to equal the gradient norm. Before the fix it was 9-41% off.
    eps = 1e-2
    for names in [list(grads)] + [[name] for name in GRAD_CHECKED]:
        norm = sum((grads[name].double() ** 2).sum() for name in names).sqrt().item()
        shift(names, norm, eps)
        up = loss(reference).item()
        shift(names, norm, -2 * eps)
        down = loss(reference).item()
        shift(names, norm, eps)
        assert (up - down) / (2 * eps) == pytest.approx(norm, rel=0.02), names if len(names) == 1 else "all parameters"
