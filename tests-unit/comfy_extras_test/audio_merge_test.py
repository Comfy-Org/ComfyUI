import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_audio import AudioMerge  # noqa: E402


@pytest.mark.parametrize("method", ["add", "subtract", "mean", "multiply"])
def test_merge_normalizes_each_recording_without_changing_stereo_balance(method):
    tracks = torch.tensor([[[0.25, -0.25], [0.125, 0.0]], [[-3.0, 0.0], [1.5, 0.0]]])
    overlay = torch.full((1, 1, 2), 0.5)

    def merge(waveform):
        return AudioMerge.execute(
            {"waveform": waveform, "sample_rate": 48000},
            {"waveform": overlay, "sample_rate": 48000},
            method,
        ).result[0]["waveform"]

    expected = torch.cat([merge(track) for track in tracks.split(1)])
    merged = merge(tracks)
    torch.testing.assert_close(merged, expected)
    if method == "add":
        torch.testing.assert_close(merged[0], tracks[0] + 0.5)
        torch.testing.assert_close(merged[1], torch.tensor([[-1.0, 0.2], [0.8, 0.2]]))
