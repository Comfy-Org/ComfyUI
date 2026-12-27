import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402


def make_conv(groups=1):
    torch.manual_seed(18679)
    conv = comfy.ops.disable_weight_init.Conv3d(16, 16, 3, padding=(0, 1, 1), groups=groups)
    with torch.no_grad():
        conv.weight.normal_()
        conv.bias.normal_()
    return conv, torch.randn(1, 16, 1, 8, 8)


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")),
])
def test_single_frame_causal_conv_matches_zero_padded_conv3d(device, groups):
    conv, x = make_conv(groups)
    with torch.no_grad():
        expected = F.conv3d(F.pad(x, (0, 0, 0, 0, 2, 0)), conv.weight, conv.bias, padding=(0, 1, 1), groups=groups)
        actual = conv.to(device)(x.to(device), autopad="causal_zero")
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-4, atol=1e-4)


def test_single_frame_causal_conv_passes_contiguous_weight(monkeypatch):
    # MPS in torch before 2.14 gives wrong values for a strided conv2d weight.
    # This check finds the fault on a machine without MPS or with a newer torch.
    conv, x = make_conv()
    conv2d = F.conv2d
    contiguous = []

    def record_conv2d(input, weight, *args, **kwargs):
        contiguous.append(weight.is_contiguous())
        return conv2d(input, weight, *args, **kwargs)

    monkeypatch.setattr(F, "conv2d", record_conv2d)
    with torch.no_grad():
        conv(x, autopad="causal_zero")
    assert contiguous == [True]
