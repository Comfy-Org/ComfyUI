import unittest

import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import nodes
from comfy.sampler_helpers import prepare_mask


class TestSetLatentNoiseMask(unittest.TestCase):
    def test_single_row_masks_preserve_audio_batches(self):
        latent = torch.zeros(2, 64, 4)
        mask = torch.tensor([[[0.0, 0.5, 1.0, 0.0]], [[1.0, 0.0, 0.0, 0.5]]])

        masked, = nodes.SetLatentNoiseMask().set_mask({"samples": latent}, mask)
        prepared = prepare_mask(masked["noise_mask"], latent.shape, latent.device)

        torch.testing.assert_close(prepared, mask.expand_as(latent))

    def test_single_row_image_mask_keeps_height(self):
        latent = torch.zeros(1, 4, 8, 8)
        mask = torch.ones(1, 1, 8)

        masked, = nodes.SetLatentNoiseMask().set_mask({"samples": latent}, mask)

        self.assertEqual(masked["noise_mask"].shape, (1, 1, 1, 8))

    def test_two_row_mask_keeps_height_for_audio(self):
        latent = torch.zeros(1, 64, 4)
        mask = torch.tensor([[[0.0, 0.5, 1.0, 0.0], [1.0, 0.0, 0.0, 0.5]]])

        masked, = nodes.SetLatentNoiseMask().set_mask({"samples": latent}, mask)

        self.assertEqual(masked["noise_mask"].shape, (1, 1, 2, 4))
        torch.testing.assert_close(masked["noise_mask"], mask.unsqueeze(1))
