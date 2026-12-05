import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.cldm.cldm import ControlNet
import comfy.ops


def _make_union_controlnet():
    model = ControlNet(
        image_size=16,
        in_channels=4,
        model_channels=320,
        hint_channels=3,
        num_res_blocks=1,
        channel_mult=(1,),
        num_heads=4,
        use_spatial_transformer=True,
        transformer_depth=[0],
        context_dim=32,
        transformer_depth_middle=-1,
        union_controlnet_num_control_type=8,
        dtype=torch.float32,
        device=torch.device("cpu"),
        operations=comfy.ops.disable_weight_init,
    )
    torch.manual_seed(0)
    for param in model.parameters():
        nn.init.normal_(param, std=0.05)
    return model.eval().requires_grad_(False)


def test_union_controlnet_merge_appends_latent_token():
    model = _make_union_controlnet()
    recorded = []
    handle = model.transformer_layes.register_forward_pre_hook(
        lambda _mod, args: recorded.append(args[0].detach().clone())
    )

    hint = torch.randn(1, 2, 3, 16, 16)
    sample = torch.randn(2, 320, 4, 4)
    emb = torch.randn(2, 320 * 4)
    context = torch.randn(2, 4, 32)

    try:
        out = model.union_controlnet_merge(hint, [6], emb, context, sample=sample)
    finally:
        handle.remove()

    assert len(recorded) == 1
    assert recorded[0].shape == (2, 2, 320)
    expected_sample_token = torch.mean(sample, dim=(2, 3))
    torch.testing.assert_close(recorded[0][:, 1], expected_sample_token)
    assert out.shape == (2, 320, 2, 2)


def test_union_controlnet_merge_cfg_batch_broadcast():
    model = _make_union_controlnet()
    emb = torch.randn(2, 320 * 4)
    context = torch.randn(2, 4, 32)

    # Hint has batch 1 while noisy sample has batch 2 (standard CFG batch).
    out_hint1 = model.union_controlnet_merge(
        torch.randn(1, 1, 3, 16, 16),
        [6],
        emb[:1],
        context[:1],
        sample=torch.randn(2, 320, 2, 2),
    )
    assert out_hint1.shape == (2, 320, 2, 2)

    # Hint has batch 2 while sample has batch 1.
    out_sample1 = model.union_controlnet_merge(
        torch.randn(1, 2, 3, 16, 16),
        [6],
        emb,
        context,
        sample=torch.randn(1, 320, 2, 2),
    )
    assert out_sample1.shape == (2, 320, 2, 2)


def test_union_controlnet_merge_legacy_four_arg_call():
    model = _make_union_controlnet()
    hint = torch.randn(1, 1, 3, 16, 16)
    emb = torch.randn(1, 320 * 4)
    context = torch.randn(1, 4, 32)

    out = model.union_controlnet_merge(hint, [0], emb, context)
    assert out.shape == (1, 320, 2, 2)


def test_union_controlnet_forward_passes_conv_in_sample_and_runs_once():
    model = _make_union_controlnet()
    conv_calls = 0
    seen_samples = []

    def count_input_0(_mod, _args):
        nonlocal conv_calls
        conv_calls += 1

    hook = model.input_blocks[0].register_forward_pre_hook(count_input_0)

    orig_merge = model.union_controlnet_merge

    def spy_merge(hint, control_type, emb, context, sample=None):
        seen_samples.append(sample)
        return orig_merge(hint, control_type, emb, context, sample=sample)

    model.union_controlnet_merge = spy_merge

    x = torch.randn(2, 4, 4, 4)
    hint = torch.randn(1, 2, 3, 32, 32)
    timesteps = torch.tensor([500, 500])
    context = torch.randn(2, 4, 32)

    try:
        result = model.forward(x, hint, timesteps, context, control_type=[6])
        expected_h0 = model.input_blocks[0](x, None, None)
    finally:
        hook.remove()

    assert conv_calls == 2  # once during forward, once when computing expected_h0 above
    assert len(seen_samples) == 1
    assert seen_samples[0] is not None
    torch.testing.assert_close(seen_samples[0], expected_h0)
    assert len(result["output"]) == len(model.input_blocks)
    assert len(result["middle"]) == 1
