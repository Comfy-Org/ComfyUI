from unittest.mock import patch

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy.sd import VAE  # noqa: E402
from comfy.taesd.taehv import TAEHV  # noqa: E402


@pytest.mark.parametrize("batch_size", [3, 5])
def test_taehv_unbatched_video_decode(batch_size):
    sd = {k: torch.zeros_like(v) for k, v in TAEHV(16).state_dict().items()}
    vae = VAE(sd=sd, device=torch.device("cpu"), dtype=torch.float32)
    frames = torch.zeros(5, 16, 2, 3)
    budget = batch_size * vae.memory_used_decode(frames.shape, vae.vae_dtype)

    with patch("comfy.model_management.load_models_gpu"), patch.object(vae.patcher, "get_free_memory", return_value=budget):
        decoded = vae.decode(frames)

    assert decoded.shape == (1, 17, 16, 24, 3)
