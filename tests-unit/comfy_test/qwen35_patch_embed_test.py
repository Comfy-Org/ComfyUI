import pytest
import torch
import torch.nn.functional as F

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops  # noqa: E402
from comfy.text_encoders.qwen35 import Qwen35VisionPatchEmbed  # noqa: E402

CONFIG = {"patch_size": 4, "temporal_patch_size": 2, "in_channels": 3, "hidden_size": 16}


def make_embed(operations):
    embed = Qwen35VisionPatchEmbed(CONFIG, dtype=torch.float32, ops=operations)
    for param in embed.parameters():
        param.data.normal_()
    return embed


@pytest.mark.parametrize("operations", [comfy.ops.disable_weight_init, comfy.ops.manual_cast])
def test_patch_embed_matches_conv3d(operations):
    embed = make_embed(operations)
    x = torch.randn(7, 3 * 2 * 4 * 4)

    expected = F.conv3d(x.view(-1, 3, 2, 4, 4), embed.proj.weight, embed.proj.bias, stride=(2, 4, 4)).view(-1, 16)

    torch.testing.assert_close(embed(x), expected)


def test_patch_embed_avoids_conv3d(monkeypatch):
    # Conv3d with cudnn disabled segfaults on ROCm (#18540), so the patch embed must not run it.
    embed = make_embed(comfy.ops.disable_weight_init)

    def fail(*args, **kwargs):
        raise AssertionError("the patch embed ran a Conv3d")

    monkeypatch.setattr(torch.nn.Conv3d, "_conv_forward", fail)
    monkeypatch.setattr(comfy.ops.disable_weight_init.Conv3d, "_conv_forward", fail)

    assert embed(torch.randn(5, 3 * 2 * 4 * 4)).shape == (5, 16)
