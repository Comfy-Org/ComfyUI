from unittest import mock

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
import comfy.sd  # noqa: E402


@pytest.mark.parametrize("compression, tile", [(4, 64), (8, 64), (16, 32), (32, 16)])
def test_fallback_tile_size_after_oom(compression, tile):
    vae = comfy.sd.VAE(no_init=True)
    vae.first_stage_model = mock.Mock(comfy_decode_estimate_is_reliable=False, comfy_has_chunked_io=False)
    vae.first_stage_model.decode.side_effect = comfy.model_management.OOM_EXCEPTION("out of memory")
    vae.patcher = mock.Mock(**{"get_free_memory.return_value": 1})
    vae.memory_used_decode = lambda shape, dtype: 1
    vae.seamless_tiling = (False, False)
    vae.device = vae.output_device = torch.device("cpu")
    vae.vae_dtype = torch.float32
    vae.upscale_ratio = compression
    vae.latent_dim = 2
    vae.extra_1d_channel = None
    vae.handles_tiling = vae.disable_offload = False
    with mock.patch("comfy.model_management.load_models_gpu"), \
            mock.patch.object(vae, "decode_tiled_", return_value=torch.zeros(1, 3, 8, 8)) as tiled:
        vae.decode(torch.zeros(1, 4, 128, 128))
    tiled.assert_called_once_with(mock.ANY, tile_x=tile, tile_y=tile, overlap=tile // 4)
