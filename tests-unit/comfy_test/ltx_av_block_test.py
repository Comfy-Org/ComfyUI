import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops
from comfy.ldm.lightricks.av_model import BasicAVTransformerBlock


def test_video_to_audio_uses_video_before_audio_to_video():
    torch.manual_seed(0)
    block = BasicAVTransformerBlock(32, 16, 4, 2, 8, 8, v_context_dim=32, a_context_dim=16, operations=comfy.ops.disable_weight_init)
    for p in block.parameters():
        torch.nn.init.normal_(p, std=0.1)
    video, audio, timestep = torch.randn(1, 16, 32), torch.randn(1, 8, 16), torch.randn(1, 1, 6 * 32)

    def run(**options):
        return block(
            (video.clone(), audio.clone()), v_context=torch.ones(1, 4, 32), a_context=torch.ones(1, 4, 16),
            v_timestep=timestep, a_timestep=timestep[..., :6 * 16],
            v_cross_scale_shift_timestep=timestep[..., :4 * 32], a_cross_scale_shift_timestep=timestep[..., :4 * 16],
            v_cross_gate_timestep=timestep[..., :32], a_cross_gate_timestep=timestep[..., :16],
            transformer_options=options,
        )

    both = run()
    without_a2v = run(a2v_cross_attn=False)
    assert not torch.equal(both[0], without_a2v[0])
    torch.testing.assert_close(both[1], without_a2v[1])
