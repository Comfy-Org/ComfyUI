import json
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_prefetch as prefetch
import comfy.samplers
import comfy.sd
from comfy.ldm.wan.model_moback import MoBackModel

CPU_OPTIONS = {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu"), "dtype": torch.float32}


def load_moback(sparsity, num_layers=1):
    dit = MoBackModel(dim=128, num_heads=1, num_layers=num_layers, ffn_dim=64, operations=nn, device="meta")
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
    comfy.sd.save_checkpoint(path, original, metadata={"config": '{"vae": {}}'})
    _, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    assert json.loads(metadata["config"]) == {"vae": {}, "transformer": {"model_type": "moback", "vsa_sparsity": expected}}
    reloaded = comfy.sd.load_diffusion_model(path, model_options=CPU_OPTIONS, disable_dynamic=True)

    dit = reloaded.model.diffusion_model
    assert isinstance(dit, MoBackModel)
    assert dit.blocks[0].self_attn.vsa_sparsity == expected
    torch.testing.assert_close(dit.segment_role_embedding.weight, original.model.diffusion_model.segment_role_embedding.weight)


@pytest.mark.parametrize("target_only", [False, True])
def test_final_block_selects_target_once(target_only):
    dit = load_moback("0.9").model.diffusion_model
    x = torch.zeros(1, 16, 2, 2, 2)
    # One token per frame, in reference, target, source order.
    tokens = torch.arange(5.0).view(1, 5, 1).expand(1, 5, 128)
    target = tokens[:, 1:3]
    replace = Mock(return_value={"img": target if target_only else tokens})
    patch = Mock(side_effect=lambda args: args)
    options = {"patches_replace": {"dit": {("double_block", 0): replace}}, "patches": {"double_block": [patch]}}

    result = dit(x, torch.ones(1), torch.zeros(1, 1, 4096), source_latents=x,
                 moback_reference_latents=x[:, :, :1], transformer_options=options)

    assert result.shape == x.shape
    torch.testing.assert_close(patch.call_args.args[0]["img"], target)
    assert patch.call_args.args[0]["img_offset"] == 0


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_failed_block_cancels_prefetch(monkeypatch, cleanup_fails):
    dit = load_moback("none", num_layers=2).model.diffusion_model
    queue = [None, *dit.blocks, None]
    pin = Mock(return_value=(None, False))
    release = Mock(side_effect=RuntimeError("unpin failed") if cleanup_fails else None)
    abort_graph = Mock(side_effect=RuntimeError("abort failed") if cleanup_fails else None)
    monkeypatch.setattr(prefetch, "make_prefetch_queue", lambda *args: queue)
    monkeypatch.setattr(prefetch, "pin_modules", pin)
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", release)
    monkeypatch.setattr(prefetch, "cleanup_malloc_graph", abort_graph)
    failure = RuntimeError("replacement block failed")
    options = {"patches_replace": {"dit": {("double_block", 0): Mock(side_effect=failure)}}}

    with pytest.raises(RuntimeError) as exc:
        dit(torch.zeros(1, 16, 1, 2, 2), torch.ones(1), torch.zeros(1, 1, 4096), transformer_options=options)

    assert exc.value is failure
    pin.assert_called_once()
    release.assert_called_once_with(dit.blocks[0], [])
    abort_graph.assert_called_once()
    assert not queue


@pytest.mark.parametrize("indices", [[[4, 6]], torch.tensor([[4, 6]])], ids=["list", "tensor"])
def test_reference_anchors_are_local_to_temporal_area(indices):
    model = load_moback("0.9").model
    x = torch.zeros(1, 16, 9, 2, 2)
    anchors = model.extra_conds(noise=x, anchor_latent_indices=indices)["anchor_latent_indices"]
    assert anchors.process_cond(1, area=(5, 2, 2, 4, 0, 0)).cond.tolist() == [[0, 2]]
    assert anchors.process_cond(1, area=(2, 2, 0, 0)).cond.tolist() == [[4, 6]]
    with pytest.raises(ValueError, match="temporal sampling area"):
        anchors.process_cond(1, area=(2, 2, 2, 4, 0, 0))


def test_wan_rope_transform_keeps_reference_target_and_source_aligned():
    dit = load_moback("0.9").model.diffusion_model
    block = Mock(side_effect=lambda args, extra: {"img": args["img"]})
    options = {"patches_replace": {"dit": {("double_block", 0): block}},
               "rope_options": {"scale_t": 2.0, "shift_y": 0.5, "shift_x": 257.0}}
    x = torch.zeros(1, 16, 2, 2, 2)
    dit(x, torch.ones(1), torch.zeros(1, 1, 4096), source_latents=x, moback_reference_latents=x[:, :, :1],
        anchor_latent_indices=torch.tensor([[1]]), transformer_options=options)
    expected = dit.rope_encode(2, 2, 2, device=x.device, dtype=torch.float32, transformer_options=options)
    torch.testing.assert_close(block.call_args.args[0]["pe"], expected[:, [1, 0, 1, 0, 1]])


def test_failed_stream_wait_keeps_prefetch_reachable(monkeypatch):
    stream = Mock()
    stream.wait_stream.side_effect = [RuntimeError("stream wait failed"), None]
    module = nn.Module()
    queue = [(stream, (module, [])), None]
    release = Mock()
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: None)
    monkeypatch.setattr(prefetch, "cleanup_prefetched_modules", release)
    with pytest.raises(RuntimeError, match="stream wait failed"):
        prefetch.prefetch_queue_pop(queue, torch.device("cpu"), None)
    release.assert_not_called()
    prefetch.cleanup_prefetch_queue(queue, torch.device("cpu"))
    release.assert_called_once_with(module, [])
    assert not queue
