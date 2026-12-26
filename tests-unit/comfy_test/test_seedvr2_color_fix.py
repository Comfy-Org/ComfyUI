import torch

from comfy.ldm.seedvr.color_fix import lab_color_transfer


def test_lab_color_transfer_does_not_modify_inputs():
    torch.manual_seed(0)
    content = torch.rand(1, 3, 16, 16) * 2 - 1
    style = torch.rand(1, 3, 16, 16) * 2 - 1
    content_before = content.clone()
    style_before = style.clone()

    lab_color_transfer(content, style)

    assert torch.equal(content, content_before)
    assert torch.equal(style, style_before)
