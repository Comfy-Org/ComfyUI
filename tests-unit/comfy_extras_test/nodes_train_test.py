import pytest
import torch

from comfy.cli_args import args
from comfy.nested_tensor import NestedTensor

if not torch.cuda.is_available():
    args.cpu = True

from comfy_extras import nodes_train  # noqa: E402


@pytest.mark.parametrize("bucket_mode", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_training_rejects_nested_samples(bucket_mode, mixed):
    video = torch.zeros(2, 4, 2, 4, 4)
    audio = torch.zeros(2, 8, 4)
    inputs = [{"samples": NestedTensor([video, audio])}]
    if mixed:
        inputs.insert(0, {"samples": video})

    with pytest.raises(TypeError, match="TrainLoraNode.*torch.Tensor.*NestedTensor"):
        if bucket_mode:
            latents = nodes_train._process_latents_bucket_mode(inputs)
        else:
            latents = nodes_train._process_latents_standard_mode(inputs)
        nodes_train._prepare_latents_and_count(latents, torch.float32, bucket_mode)


@pytest.mark.parametrize("bucket_mode", [False, True])
def test_training_counts_tensor_batches(bucket_mode):
    inputs = [{"samples": torch.zeros(size, 4, 8, 8)} for size in (2, 1)]
    if bucket_mode:
        latents = nodes_train._process_latents_bucket_mode(inputs)
    else:
        latents = nodes_train._process_latents_standard_mode(inputs)

    prepared, count, multi_res = nodes_train._prepare_latents_and_count(latents, torch.float16, bucket_mode)

    assert count == 3
    assert not multi_res
    if bucket_mode:
        assert [batch.shape[0] for batch in prepared] == [2, 1]
        assert all(batch.dtype == torch.float16 for batch in prepared)
    else:
        assert prepared.shape == (3, 4, 8, 8)
        assert prepared.dtype == torch.float16
