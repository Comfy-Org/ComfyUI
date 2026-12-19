from unittest import mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.ops  # noqa: E402


def _run(frames, **conv_args):
    """Run a causal_zero Conv3d with the card check passing.

    Returns the input, the output, a plain torch Conv3d with the same weights and whether conv2d was used.
    """
    torch.manual_seed(0)
    reference = torch.nn.Conv3d(4, 6, **conv_args)
    conv = comfy.ops.disable_weight_init.Conv3d(4, 6, **conv_args)
    conv.load_state_dict(reference.state_dict())
    x = torch.randn(1, 4, frames, 9, 7)
    with mock.patch("comfy.ops._single_frame_as_2d_wanted", return_value=True), \
            mock.patch("torch.nn.functional.conv2d", wraps=torch.nn.functional.conv2d) as conv2d:
        out = conv(x, autopad="causal_zero")
    return x, out, reference, conv2d.called


@pytest.mark.parametrize("conv_args", [
    {"kernel_size": 1},
    {"kernel_size": 3, "padding": (0, 1, 1)},
    {"kernel_size": 3, "stride": (1, 2, 2), "bias": False},
])
def test_single_frame_runs_as_2d(conv_args):
    x, out, reference, used_2d = _run(1, **conv_args)
    assert used_2d
    # causal_zero is the same as padding the missing earlier frames with zeros
    earlier = torch.zeros_like(x).repeat(1, 1, reference.kernel_size[0] - 1, 1, 1)
    torch.testing.assert_close(out, reference(torch.cat([earlier, x], dim=2)), atol=1e-5, rtol=0)


@pytest.mark.parametrize("frames, conv_args", [
    (3, {"kernel_size": (1, 3, 3)}),
    (1, {"kernel_size": (1, 3, 3), "padding": (1, 1, 1)}),
    (1, {"kernel_size": (1, 3, 3), "padding": (0, 1, 1), "padding_mode": "replicate"}),
])
def test_other_shapes_stay_3d(frames, conv_args):
    _, _, _, used_2d = _run(frames, **conv_args)
    assert not used_2d


@pytest.mark.parametrize("gpu, dtype, wanted", [
    ("NVIDIA GeForce GTX 1660 SUPER", torch.float32, True),
    ("NVIDIA GeForce GTX 1660 SUPER", torch.bfloat16, False),
    ("NVIDIA GeForce RTX 3060", torch.float32, False),
])
def test_only_fp32_on_16_series(gpu, dtype, wanted):
    x = mock.Mock(dtype=dtype, device=torch.device("cuda:0"))
    comfy.model_management.is_nvidia_16_series.cache_clear()
    try:
        with mock.patch("torch.version.cuda", "13.0"), \
                mock.patch("torch.cuda.get_device_properties") as properties:
            properties.return_value.name = gpu
            assert comfy.ops._single_frame_as_2d_wanted(x) is wanted
    finally:
        comfy.model_management.is_nvidia_16_series.cache_clear()
