from types import SimpleNamespace

import pytest
import torch

from comfy_extras.nodes_wan import WanHuMoImageToVideo, WanInfiniteTalkToVideo, WanSoundImageToVideo, WanSoundImageToVideoExtend


@pytest.mark.parametrize("node", [WanSoundImageToVideo, WanSoundImageToVideoExtend, WanHuMoImageToVideo, WanInfiniteTalkToVideo])
def test_wan_requires_per_layer_audio_features(node):
    audio = {"encoded_audio": torch.zeros(1, 25, 3584), "encoded_audio_all_layers": (), "audio_samples": 16000}
    with pytest.raises(ValueError, match="per-layer audio features"):
        if node is WanSoundImageToVideoExtend:
            node.execute([], [], None, 5, {"samples": torch.zeros(1, 16, 2, 8, 8)}, audio_encoder_output=audio)
        elif node is WanInfiniteTalkToVideo:
            node.execute({"mode": "single_speaker"}, SimpleNamespace(clone=lambda: None), None, [], [], None, 64, 64, 5, audio, 1)
        else:
            node.execute([], [], None, 64, 64, 5, 1, audio_encoder_output=audio)


def test_wan_sound_uses_per_layer_audio_features():
    audio = {"encoded_audio_all_layers": (torch.ones(1, 50, 4), torch.full((1, 50, 4), 2.0))}
    cond = [[torch.zeros(1, 1, 4), {}]]
    pos, neg, _ = WanSoundImageToVideo.execute(cond, cond, None, 64, 64, 5, 1, audio_encoder_output=audio).args
    torch.testing.assert_close(pos[0][1]["audio_embed"][0, :, 0, 0], torch.tensor([1.0, 2.0]))
    assert torch.count_nonzero(neg[0][1]["audio_embed"]) == 0
