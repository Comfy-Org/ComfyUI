import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy_extras.nodes_audio import AudioConcat  # noqa: E402


def audio(channels, value):
    return {"waveform": torch.full((1, channels, 4), value), "sample_rate": 44100}


@pytest.mark.parametrize("direction", ["after", "before"])
@pytest.mark.parametrize("channels_1,channels_2", [(6, 2), (2, 6), (6, 1), (1, 6)])
def test_concat_pads_missing_channels_with_silence(channels_1, channels_2, direction):
    output = AudioConcat.execute(audio(channels_1, 1.0), audio(channels_2, 0.5), direction).args[0]["waveform"]

    assert output.shape == (1, 6, 8)
    clips = [(channels_1, 1.0, output[..., :4]), (channels_2, 0.5, output[..., 4:])]
    if direction == "before":
        clips = [(channels_1, 1.0, output[..., 4:]), (channels_2, 0.5, output[..., :4])]
    for channels, value, clip in clips:
        used = max(channels, 2)
        assert torch.all(clip[:, :used] == value)
        assert torch.all(clip[:, used:] == 0)


@pytest.mark.parametrize("channels_1,channels_2,expected", [(1, 1, 2), (1, 2, 2), (2, 2, 2), (6, 6, 6)])
def test_concat_keeps_existing_channel_handling(channels_1, channels_2, expected):
    output = AudioConcat.execute(audio(channels_1, 1.0), audio(channels_2, 0.5), "after").args[0]["waveform"]

    assert output.shape == (1, expected, 8)
    assert torch.all(output[..., :4] == 1.0)
    assert torch.all(output[..., 4:] == 0.5)
