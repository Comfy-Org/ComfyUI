import torch

from node_helpers import image_alpha_fix


def test_image_alpha_fix_expands_grayscale():
    source = torch.full((1, 2, 2, 1), 0.5)

    _, fixed = image_alpha_fix(torch.zeros(1, 2, 2, 3), source)
    assert torch.equal(fixed, source.expand(1, 2, 2, 3))

    _, fixed = image_alpha_fix(torch.zeros(1, 2, 2, 4), source)
    assert torch.equal(fixed[..., :3], source.expand(1, 2, 2, 3))
    assert torch.equal(fixed[..., 3], torch.ones(1, 2, 2))


def test_image_alpha_fix_keeps_grayscale_alpha():
    source = torch.tensor([0.5, 0.25]).expand(1, 2, 2, 2)

    _, fixed = image_alpha_fix(torch.zeros(1, 2, 2, 4), source)
    assert torch.equal(fixed, torch.tensor([0.5, 0.5, 0.5, 0.25]).expand(1, 2, 2, 4))

    _, fixed = image_alpha_fix(torch.zeros(1, 2, 2, 3), source)
    assert torch.equal(fixed, torch.full((1, 2, 2, 3), 0.5))


def test_image_alpha_fix_pads_rgb_to_rgba():
    destination = torch.zeros(1, 2, 2, 4)
    source = torch.full((1, 2, 2, 3), 0.5)

    _, fixed = image_alpha_fix(destination, source)

    assert fixed.shape == destination.shape
    assert torch.equal(fixed[..., :3], source)
    assert torch.equal(fixed[..., 3], torch.ones_like(fixed[..., 3]))
