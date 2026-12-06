import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.utils  # noqa: E402


def _parts():
    return [torch.arange(2 * 4 * 3 * 2 * 2, dtype=torch.float32).reshape(2, 4, 3, 2, 2),
            torch.arange(2 * 8 * 5, dtype=torch.float32).reshape(2, 8, 5)]


def test_pack_unpack_round_trip():
    parts = _parts()
    packed, shapes = comfy.utils.pack_latents(parts)
    assert packed.shape == (2, 1, 4 * 3 * 2 * 2 + 8 * 5)
    for got, want in zip(comfy.utils.unpack_latents(packed, shapes), parts):
        assert torch.equal(got, want)


def test_pack_latents_accepts_a_one_shot_iterable():
    packed, shapes = comfy.utils.pack_latents(t for t in _parts())
    want, want_shapes = comfy.utils.pack_latents(_parts())
    assert torch.equal(packed, want) and shapes == want_shapes


def test_pack_latents_moves_parts_to_the_first_parts_device():
    # --gpu-only can hand back the audio part on the CPU while the video part is on the GPU
    video, audio = _parts()
    packed, _ = comfy.utils.pack_latents([video.to("meta"), audio])
    assert packed.device.type == "meta"
    assert packed.shape == (2, 1, 4 * 3 * 2 * 2 + 8 * 5)
