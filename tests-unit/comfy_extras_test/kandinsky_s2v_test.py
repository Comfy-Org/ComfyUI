from types import SimpleNamespace

import torch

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
    torch.testing.assert_close(pos[0][1]["reference_motion"][0, 0, :, 0, 0], torch.arange(18.0, 48.0))
    torch.testing.assert_close(pos[0][1]["audio_embed"][0, :17, 0], torch.arange(183.0, 200.0))
    assert torch.count_nonzero(pos[0][1]["audio_embed"][:, 17:]) == 0
    assert torch.count_nonzero(neg[0][1]["audio_embed"]) == 0


def test_s2v_first_chunk_reserves_motion_memory(monkeypatch):
    from comfy.model_base import BaseModel, KandinskyS2V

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
    from comfy.ldm.kandinsky5 import model

    layer = model.FrameAlignedCrossAttention(8, 4, {"operations": torch.nn})
    x = torch.randn(1, 6, 8)
    audio = torch.randn(1, 5, 8)
    monkeypatch.setattr(model, "optimized_attention", model.attention_flash)
    out = layer(x, audio, 2, [1, 4])
    assert "Flash Attention failed" not in caplog.text
    # The first frame has only one audio token. Padding must not affect its values.
    expected = layer.out_layer(layer.to_value(audio[:, :1]))
    torch.testing.assert_close(out[:, :3], expected.expand(-1, 3, -1))
