from types import SimpleNamespace

import pytest
import torch

from comfy.ldm.kandinsky5 import model
from comfy.ldm.modules.attention import attention_flash
from comfy.model_base import BaseModel, KandinskyS2V
from comfy_extras.nodes_kandinsky5 import KandinskyS2VImageToVideo


def test_s2v_previous_chunks_align_motion_and_speech():
    # Three 16-latent chunks each cover 61 video frames. Memory spans the last two.
    previous = torch.arange(48.0).reshape(3, 1, 16, 1, 1).expand(3, 16, 16, 8, 8)
    audio = torch.arange(200.0).reshape(1, 200, 1)
    vae = SimpleNamespace(encode=lambda image: torch.zeros(1, 16, 1, 8, 8))
    cond = [[torch.zeros(1, 4, 8), {}]]
    pos, neg, latent = KandinskyS2VImageToVideo.execute(
        cond, cond, vae, 64, 64, 61, torch.zeros(1, 64, 64, 3),
        audio_encoder_output={"encoded_audio": audio}, previous_latent={"samples": previous},
    ).args
    assert latent["samples"].shape == (1, 16, 16, 8, 8)
    assert pos[0][1]["reference_motion"] is previous
    s2v = object.__new__(KandinskyS2V)
    s2v.concat_keys = ()
    s2v.diffusion_model = SimpleNamespace(memory_frames=model.KandinskyS2V.memory_frames)
    s2v.process_latent_in = lambda x: x
    motion = s2v.extra_conds(pooled_output=None, **pos[0][1])["reference_motion"].cond
    torch.testing.assert_close(motion[0, 0, :, 0, 0], torch.arange(18.0, 48.0))
    short = s2v.extra_conds(pooled_output=None, reference_motion=previous[:1])["reference_motion"].cond
    torch.testing.assert_close(short[0, 0, :, 0, 0], torch.nn.functional.pad(torch.arange(16.0), (14, 0)))
    torch.testing.assert_close(pos[0][1]["audio_embed"][0, :17, 0], torch.arange(183.0, 200.0))
    assert torch.count_nonzero(pos[0][1]["audio_embed"][:, 17:]) == 0
    assert torch.count_nonzero(neg[0][1]["audio_embed"]) == 0


def test_s2v_first_chunk_reserves_motion_memory(monkeypatch):
    model = object.__new__(KandinskyS2V)
    monkeypatch.setattr(BaseModel, "memory_required", lambda self, shape, conds: (shape, conds))
    shape = [2, 16, 1, 8, 8]
    ref = torch.zeros(shape)
    first = model.extra_conds_shapes(reference_latents=[ref])
    later = model.extra_conds_shapes(reference_latents=[ref], reference_motion=torch.zeros(2, 16, 30, 8, 8))
    assert model.memory_required(shape, first) == model.memory_required(shape, later) == (
        [2, 16, 4, 8, 8], {"reference_latent": ref.shape}
    )
    assert shape[2] == 1


def test_s2v_masked_audio_skips_flash(monkeypatch, caplog):
    layer = model.FrameAlignedCrossAttention(8, 4, {"operations": torch.nn})
    x = torch.randn(1, 6, 8)
    audio = torch.randn(1, 5, 8)
    monkeypatch.setattr(model, "optimized_attention_masked", attention_flash)
    out = layer(x, audio, 2, [1, 4])
    assert "Flash Attention failed" not in caplog.text
    # The first frame has only one audio token. Padding must not affect its values.
    expected = layer.out_layer(layer.to_value(audio[:, :1]))
    torch.testing.assert_close(out[:, :3], expected.expand(-1, 3, -1))


def test_piflow_preserves_close_sigma_steps():
    policy = SimpleNamespace(n_grid=2, piflow_shift=10.0)
    grid = torch.tensor([[1.0, 3.0]])
    sigmas = torch.tensor([1.0, 0.999995, 0.0])
    options = {"sample_sigmas": sigmas}
    first = model.KandinskyS2V.piflow_velocity(policy, grid, sigmas[:1] * 1000, options)
    torch.testing.assert_close(first, grid[:, -1])
    second = model.KandinskyS2V.piflow_velocity(policy, grid, sigmas[1:2] * 1000, options)
    expected = model.KandinskyS2V.piflow_velocity(policy, grid, sigmas[1:2] * 1000, {"sample_sigmas": sigmas[1:]})
    torch.testing.assert_close(second, expected)
    assert not torch.allclose(second, first)


@pytest.mark.parametrize("schedule, index", [
    ([1.0, 1.0, 0.0], 1),
    ([1.0, 0.8, 0.8, 0.8, 0.2, 0.0], 3),
    ([1.0, 0.999995, 0.999995, 0.0], 2),
    ([1.0, 0.5, 0.5], 2),
])
def test_piflow_duplicate_sigmas(schedule, index):
    policy = SimpleNamespace(n_grid=2, piflow_shift=10.0)
    grid = torch.tensor([[1.0, 3.0]])
    sigmas = torch.tensor(schedule)
    timestep = sigmas[index:index + 1] * 1000
    actual = model.KandinskyS2V.piflow_velocity(policy, grid, timestep, {"sample_sigmas": sigmas})
    expected = model.KandinskyS2V.piflow_velocity(policy, grid, timestep, {"sample_sigmas": sigmas[index:]})
    torch.testing.assert_close(actual, expected)
