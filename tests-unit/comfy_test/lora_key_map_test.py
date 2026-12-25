import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.lora  # noqa: E402


class _StateDictModel:
    def __init__(self, keys):
        self._keys = keys

    def state_dict(self):
        return {key: None for key in self._keys}


def test_clip_key_map_default_does_not_leak_between_models():
    first = comfy.lora.model_lora_keys_clip(
        _StateDictModel(
            ["clip_l.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"]
        )
    )
    second = comfy.lora.model_lora_keys_clip(
        _StateDictModel(
            ["clip_g.transformer.text_model.encoder.layers.1.self_attn.k_proj.weight"]
        )
    )

    assert "lora_te1_text_model_encoder_layers_0_self_attn_q_proj" in first
    assert "lora_te1_text_model_encoder_layers_0_self_attn_q_proj" not in second
    assert "text_encoder.text_model.encoder.layers.1.self_attn.k_proj" in second


def test_clip_key_map_explicit_dict_is_updated_in_place():
    shared = {"existing": "value"}
    result = comfy.lora.model_lora_keys_clip(
        _StateDictModel(
            ["clip_l.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight"]
        ),
        shared,
    )

    assert result is shared
    assert shared["existing"] == "value"
    assert "lora_te1_text_model_encoder_layers_0_self_attn_q_proj" in shared
