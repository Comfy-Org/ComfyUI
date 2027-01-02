import pytest
import torch

from comfy.audio_encoders.qwen25_omni import Qwen25OmniAudioEncoder
from comfy.audio_encoders.whisper import WhisperFeatureExtractor


def test_whisper_positional_device():
    extractor = WhisperFeatureExtractor(128, torch.device("cpu"))
    assert extractor.n_samples == 480000


@pytest.mark.parametrize("length", [0, 1, 320, 321])
def test_omni_short_audio_tail(length):
    encoder = Qwen25OmniAudioEncoder(n_state=8, n_head=1, n_layer=0, output_dim=16, operations=torch.nn)
    # Use a smaller segment to exercise the 300 s boundary without loading a checkpoint.
    encoder.feature_extractor.n_samples = 16000
    audio = torch.randn(1, 1, 16321)
    head, _ = encoder(audio[..., :16000])
    assert head.shape == (1, 25, 16)
    short, _ = encoder(audio[..., 16000:16000 + length])
    assert short.shape == (1, int(length > 320), 16)
    with_tail, _ = encoder(audio[..., :16000 + length])
    torch.testing.assert_close(with_tail, torch.cat([head, short], dim=1))
