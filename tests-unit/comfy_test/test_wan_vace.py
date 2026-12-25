import pytest
import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.ldm.wan.model import VaceWanModel


def _build_tiny_vace_model():
    torch.manual_seed(0)
    model = VaceWanModel(
        patch_size=(1, 2, 2),
        text_len=4,
        in_dim=4,
        dim=24,
        ffn_dim=32,
        freq_dim=8,
        text_dim=8,
        out_dim=4,
        num_heads=2,
        num_layers=2,
        vace_layers=2,
        vace_in_dim=4,
        dtype=torch.float32,
        operations=nn,
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("modulation"):
                torch.nn.init.normal_(param, std=0.02)
    model.eval()
    return model


def _make_inputs(num_vace=1):
    torch.manual_seed(1)
    x = torch.randn(1, 4, 2, 4, 4)
    timestep = torch.tensor([500.0])
    context = torch.randn(1, 4, 8)
    vace_context = torch.randn(1, num_vace, 4, 2, 4, 4)
    return x, timestep, context, vace_context


def _attach_vace_counters(model):
    patch_calls = []
    block_calls = [0 for _ in model.vace_blocks]
    handles = []

    def patch_hook(_module, inputs, _output):
        patch_calls.append(inputs[0].shape[0])

    handles.append(model.vace_patch_embedding.register_forward_hook(patch_hook))
    for idx, block in enumerate(model.vace_blocks):
        def make_block_hook(block_idx):
            def hook(_module, _inputs, _output):
                block_calls[block_idx] += 1
            return hook
        handles.append(block.register_forward_hook(make_block_hook(idx)))

    return patch_calls, block_calls, handles


@torch.no_grad()
@pytest.mark.parametrize("vace_strength", [[0.0], [0.0, 0.0], [torch.tensor(0.0)]])
def test_vace_skips_embedding_and_blocks_when_all_strengths_zero(vace_strength):
    model = _build_tiny_vace_model()
    x, timestep, context, vace_context = _make_inputs(num_vace=len(vace_strength))
    patch_calls, block_calls, handles = _attach_vace_counters(model)
    try:
        out = model(
            x,
            timestep,
            context,
            vace_context=vace_context,
            vace_strength=vace_strength,
        )
    finally:
        for h in handles:
            h.remove()

    assert out.shape == x.shape
    assert patch_calls == []
    assert block_calls == [0, 0]


@torch.no_grad()
def test_vace_zero_strength_output_independent_of_vace_context_count():
    model = _build_tiny_vace_model()
    x, timestep, context, vace_context_two = _make_inputs(num_vace=2)

    out_one = model(
        x,
        timestep,
        context,
        vace_context=vace_context_two[:, :1],
        vace_strength=[0.0],
    )
    out_two = model(
        x,
        timestep,
        context,
        vace_context=vace_context_two,
        vace_strength=[0.0, 0.0],
    )
    assert torch.equal(out_one, out_two)


@torch.no_grad()
def test_vace_mixed_zero_and_nonzero_strength_skips_only_zero_entry():
    model = _build_tiny_vace_model()
    x, timestep, context, vace_context = _make_inputs(num_vace=2)
    patch_calls, block_calls, handles = _attach_vace_counters(model)
    try:
        out_mixed = model(
            x,
            timestep,
            context,
            vace_context=vace_context,
            vace_strength=[0.0, 0.75],
        )
    finally:
        for h in handles:
            h.remove()

    assert patch_calls == [1]
    assert block_calls == [1, 1]

    out_active_only = model(
        x,
        timestep,
        context,
        vace_context=vace_context[:, 1:2],
        vace_strength=[0.75],
    )
    assert torch.equal(out_mixed, out_active_only)


@torch.no_grad()
@pytest.mark.parametrize("nonzero_strength", [[1.0], [torch.tensor(1.0)]])
def test_vace_runs_normally_when_strength_nonzero(nonzero_strength):
    model = _build_tiny_vace_model()
    x, timestep, context, vace_context = _make_inputs(num_vace=1)

    out_zero = model(
        x,
        timestep,
        context,
        vace_context=vace_context,
        vace_strength=[0.0],
    )

    patch_calls, block_calls, handles = _attach_vace_counters(model)
    try:
        out_nonzero = model(
            x,
            timestep,
            context,
            vace_context=vace_context,
            vace_strength=nonzero_strength,
        )
    finally:
        for h in handles:
            h.remove()

    assert patch_calls == [1]
    assert block_calls == [1, 1]
    assert not torch.equal(out_zero, out_nonzero)


@torch.no_grad()
def test_vace_raises_on_mismatched_strength_and_context_lengths():
    model = _build_tiny_vace_model()
    x, timestep, context, vace_context = _make_inputs(num_vace=1)

    with pytest.raises(ValueError, match="vace_strength length"):
        model(
            x,
            timestep,
            context,
            vace_context=vace_context,
            vace_strength=[0.0, 1.0],
        )
