import pytest
import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.samplers
import comfy.sd
from comfy.ldm.wan.model_moback import MoBackModel

CPU_OPTIONS = {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "dtype": torch.float32}


def load_moback(sparsity):
    dit = MoBackModel(dim=128, num_heads=1, num_layers=1, ffn_dim=64, operations=nn, device="meta")
    weights = {key: torch.ones_like(tensor, device="cpu") for key, tensor in dit.state_dict().items()}
    return comfy.sd.load_diffusion_model_state_dict(
        weights, model_options=CPU_OPTIONS, metadata={"vsa_sparsity": sparsity}, disable_dynamic=True,
    )


@pytest.mark.parametrize(("area", "frames"), [
    ((2, 3, 1, 2), slice(None)),
    ((2, 2, 3, 1, 1, 2), slice(1, 3)),
], ids=["spatial", "spatiotemporal"])
def test_regional_sampling_crops_source_and_keeps_all_reference_frames(area, frames):
    model = load_moback("0.9").model
    source = torch.arange(16 * 4 * 5 * 7, dtype=torch.float32).reshape(1, 16, 4, 5, 7)
    references = source[:, :, :3].flip([2])
    noise = source.expand(2, -1, -1, -1, -1)
    conds = model.extra_conds(noise=noise, source_latents=source, moback_reference_latents=references)

    region = comfy.samplers.get_area_and_mult({"area": area, "model_conds": conds, "uuid": 0}, noise, torch.ones(1))

    torch.testing.assert_close(region.input_x, noise[:, :, frames, 1:3, 2:5])
    expected_source = model.process_latent_in(source[:, :, frames, 1:3, 2:5])
    expected_refs = model.process_latent_in(references[:, :, :, 1:3, 2:5])
    torch.testing.assert_close(region.conditioning["source_latents"].cond, expected_source.expand(2, -1, -1, -1, -1))
    torch.testing.assert_close(region.conditioning["moback_reference_latents"].cond, expected_refs.expand(2, -1, -1, -1, -1))


@pytest.mark.parametrize(("metadata_value", "expected"), [("0.5", 0.5), ("none", None)])
def test_checkpoint_round_trip_preserves_vsa_sparsity(tmp_path, metadata_value, expected):
    original = load_moback(metadata_value)
    path = str(tmp_path / "moback.safetensors")
    comfy.sd.save_checkpoint(path, original)
    reloaded = comfy.sd.load_diffusion_model(path, model_options=CPU_OPTIONS, disable_dynamic=True)

    dit = reloaded.model.diffusion_model
    assert isinstance(dit, MoBackModel)
    assert dit.blocks[0].self_attn.vsa_sparsity == expected
    torch.testing.assert_close(dit.segment_role_embedding.weight, original.model.diffusion_model.segment_role_embedding.weight)
