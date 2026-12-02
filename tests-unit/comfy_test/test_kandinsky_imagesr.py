import torch

import comfy.model_detection
import comfy.ops
import comfy.supported_models
from comfy.ldm.kandinsky5.imagesr import BAKED_TIMESTEPS, CREATIVITY_TIMESTEPS, KandinskyImageSR


def test_imagesr_checkpoint_detection():
    model = KandinskyImageSR(128, 256, 32, 1, operations=comfy.ops.disable_weight_init, device="meta")
    state_dict = model.state_dict()

    config = comfy.model_detection.model_config_from_unet(state_dict, "")
    assert isinstance(config, comfy.supported_models.KandinskyImageSR)
    assert config.unet_config["num_visual_blocks"] == 1
    assert config.unet_config["model_dim"] == 128
    assert config.unet_config["ff_dim"] == 256
    assert config.unet_config["time_dim"] == 32
    assert config.latent_format.shift_factor == 0.0


def test_imagesr_uses_the_same_table_row_for_explicit_and_inferred_timesteps():
    model = KandinskyImageSR(128, 256, 32, 1, dtype=torch.float32, operations=torch.nn)
    generator = torch.Generator().manual_seed(7)
    weights = model.state_dict()
    for name in ("time_embed_table", "visual_transformer_blocks.0.visual_modulation_table", "visual_transformer_blocks.0.xattn_bias_table"):
        table = weights[name]
        table.copy_(torch.randn(table.shape, dtype=table.dtype, generator=generator) * 0.01)

    latent = torch.randn((1, 16, 5, 7), generator=generator)
    t = CREATIVITY_TIMESTEPS[4][4]
    step = torch.tensor([t * 1000])
    result = model(latent, step, timestep_index=BAKED_TIMESTEPS.index(t))
    detected = model(latent, step)
    assert result.shape == latent.shape
    torch.testing.assert_close(result, detected)
