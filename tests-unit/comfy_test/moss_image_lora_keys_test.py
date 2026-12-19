import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.lora  # noqa: E402
import comfy.supported_models  # noqa: E402


def _tiny_moss_image_model():
    config = comfy.supported_models.MOSSImage({"image_model": "moss_image", "dim": 64, "ffn_dim": 128, "num_heads": 2,
                                               "num_layers": 2, "text_dim": 32, "latent_channels": 16, "fused_qkv": True})
    config.set_inference_dtype(torch.float32, None)
    return config.get_model({})


def _lora(prefix, module, rows):
    return {f"{prefix}{module}.lora_A.weight": torch.zeros(4, 64 if module.endswith(".q") else 128),
            f"{prefix}{module}.lora_B.weight": torch.zeros(rows, 4)}


def test_moss_image_loads_diffusers_style_lora_keys():
    key_map = comfy.lora.model_lora_keys_unet(_tiny_moss_image_model(), {})
    for prefix in ("diffusion_model.", "transformer."):
        patches = comfy.lora.load_lora(_lora(prefix, "layers.0.proj.ffn_down", 64), key_map)
        assert list(patches) == ["diffusion_model.layers.0.proj.ffn_down.weight"], prefix


def test_moss_image_loads_diffusers_style_split_qkv_lora_keys():
    key_map = comfy.lora.model_lora_keys_unet(_tiny_moss_image_model(), {})
    for prefix in ("diffusion_model.", "transformer."):
        patches = comfy.lora.load_lora(_lora(prefix, "layers.0.proj.q", 64), key_map)
        assert [k[0] for k in patches] == ["diffusion_model.layers.0.proj.qkv.weight"], prefix
