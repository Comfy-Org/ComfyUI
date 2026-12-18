import json

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.sd  # noqa: E402
from comfy.ldm.lightricks.model import LTXVModel  # noqa: E402
from comfy.quant_ops import QuantizedTensor  # noqa: E402


@pytest.mark.parametrize("metadata_prefix", ["model.diffusion_model.", ""])
def test_diffusion_loader_normalizes_quant_markers_once(metadata_prefix, caplog):
    config = dict(num_layers=1, attention_head_dim=4, cross_attention_dim=128, caption_channels=128)
    model = LTXVModel(**config, operations=torch.nn, dtype=torch.float32, device="cpu")
    state = model.state_dict()
    layer = "transformer_blocks.0.attn1.to_k"
    state[layer + ".weight"] = state[layer + ".weight"].to(torch.float8_e4m3fn)
    state[layer + ".weight_scale"] = torch.tensor(1.0)
    layers = {metadata_prefix + name: {"format": "float8_e4m3fn"} for name in (layer, "unknown")}
    metadata = {
        "config": json.dumps({"transformer": config}),
        "_quantization_metadata": json.dumps({"layers": layers}),
    }

    loaded = comfy.sd.load_diffusion_model_state_dict(
        {"model.diffusion_model." + k: v for k, v in state.items()},
        model_options={"load_device": torch.device("cpu"), "dtype": torch.float32},
        metadata=metadata, disable_dynamic=True,
    )

    assert isinstance(loaded.model.diffusion_model.get_submodule(layer).weight, QuantizedTensor)
    assert "unknown.comfy_quant" in caplog.text
    assert layer + ".comfy_quant" not in caplog.text
    assert "model.diffusion_model.unknown.comfy_quant" not in caplog.text
