import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("ACE Music Flash tests require CUDA", allow_module_level=True)

from comfy import samplers
from comfy.ldm.ace.music_flash import RefinerBlock
from comfy.ldm.modules.attention import attention_pytorch
from comfy.text_encoders.qwen35 import Qwen35Config, torch_chunk_gated_delta_rule


@pytest.mark.parametrize("reverse", [False, True])
def test_refiner_reuses_linear_query_with_contiguous_head_dim(reverse):
    config = Qwen35Config(hidden_size=128, intermediate_size=256, linear_num_key_heads=2, linear_num_value_heads=2,
                          linear_key_head_dim=64, linear_value_head_dim=64)
    block = RefinerBlock(config, 18, "cuda", torch.float32, torch.nn)
    for param in block.parameters():
        param.data.normal_(std=0.02)
    x = torch.randn(2, 13, 128, device="cuda")
    audio_start = 3
    conv_outputs = []
    block.linear_attn.conv1d.register_forward_hook(lambda module, args, output: conv_outputs.append(output))
    queries = []

    def attend(q, k, v, heads, **kwargs):
        queries.append(q.peek())
        return attention_pytorch(q, k, v, heads, **kwargs)

    block.comfy_attention.function = attend
    block(x, None, audio_start, reverse)

    assert len(conv_outputs) == 1
    expected = torch.nn.functional.silu(conv_outputs[0][:, :128, :x.shape[1]])
    if reverse:
        expected = expected.flip([2])
    expected = expected.unflatten(1, (2, 64)).transpose(2, 3)
    assert queries[0].stride(-1) == 1
    torch.testing.assert_close(queries[0], expected[:, :, audio_start:], rtol=0, atol=0)


def test_ab3_midpoint_start_and_nonuniform_steps():
    times = []

    def denoise(x, sigma):
        times.append(sigma.item())
        return x - sigma.square()

    initial = torch.ones(1, 1, 1, device="cuda")
    sigmas = initial.new_tensor([1., 0.75, 0.3, 0.])
    output = samplers.sampler_object("ab3").sampler_function(denoise, initial, sigmas, disable=True)
    assert times == pytest.approx([1., 0.875, 0.75, 0.3])
    torch.testing.assert_close(output, initial / 2)


@pytest.mark.parametrize("shape", [(2, 4, 8, 8), (2, 16, 3, 4, 4)])
def test_ab3_with_image_and_video_latents(shape):
    def denoise(x, sigma, velocity):
        return x - sigma.reshape(-1, *([1] * (x.ndim - 1))) * velocity

    initial = torch.zeros(shape, device="cuda")
    sigmas = initial.new_tensor([12.0, 6.5, 6.5, 1.2, 0.0])
    result = samplers.sampler_object("ab3").sampler_function(
        denoise, initial, sigmas, extra_args={"velocity": 0.25}, disable=True)
    torch.testing.assert_close(result, initial - 3.0)


def test_delta_rule_can_allocate_its_initial_state_during_cuda_capture():
    q = torch.randn(1, 8, 2, 16, device="cuda")
    gates = torch.full(q.shape[:3], -0.5, device=q.device)
    beta = gates.sigmoid()
    expected, _ = torch_chunk_gated_delta_rule(q, q, q, gates, beta, chunk_size=8)
    actual = torch.empty_like(expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual.copy_(torch_chunk_gated_delta_rule(q, q, q, gates, beta, chunk_size=8)[0])
    graph.replay()
    torch.testing.assert_close(actual, expected)
