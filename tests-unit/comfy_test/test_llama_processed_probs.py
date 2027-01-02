import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy.text_encoders.llama import BaseGenerate  # noqa: E402


class _DummyLlama(BaseGenerate):
    pass


def test_processed_probs_top_p_filters_tail_without_in_place_mask_mutation(monkeypatch):
    ge_ptrs: list[int] = []
    scatter_src_ptrs: list[int] = []
    orig_ge = torch.Tensor.__ge__
    orig_scatter_ = torch.Tensor.scatter_

    def tracked_ge(self, other):
        out = orig_ge(self, other)
        if out.dtype == torch.bool:
            ge_ptrs.append(out.untyped_storage().data_ptr())
        return out

    def tracked_scatter_(self, dim, index, src):
        if isinstance(src, torch.Tensor) and src.dtype == torch.bool:
            scatter_src_ptrs.append(src.untyped_storage().data_ptr())
        return orig_scatter_(self, dim, index, src)

    monkeypatch.setattr(torch.Tensor, "__ge__", tracked_ge)
    monkeypatch.setattr(torch.Tensor, "scatter_", tracked_scatter_)

    llama = _DummyLlama()
    # Sorted probs: ~[0.72, 0.24, 0.03, 0.01]. With top_p=0.9, index 1 (0.72) and index 2 (0.96 >= 0.9) stay;
    # tail indices 0 and 3 are removed. With top_p=0.5, the top token alone is >= top_p and must stay.
    logits = torch.tensor([[1.0, 4.3, 3.2, 0.0]])
    probs, top_indices = llama.processed_probs(logits, temperature=1.0, top_k=0, top_p=0.9, min_p=0.0)

    assert top_indices is None
    assert torch.isclose(probs.sum(), torch.tensor(1.0))
    assert probs[0, 1] > 0.7 and probs[0, 2] > 0.2
    assert probs[0, 0] == 0.0 and probs[0, 3] == 0.0
    assert ge_ptrs and scatter_src_ptrs
    assert scatter_src_ptrs[-1] not in ge_ptrs

    tight_probs, _ = llama.processed_probs(logits, temperature=1.0, top_k=0, top_p=0.5, min_p=0.0)
    assert torch.isclose(tight_probs[0, 1], torch.tensor(1.0))
    assert torch.all(tight_probs[0, [0, 2, 3]] == 0.0)


@pytest.mark.parametrize("logits_shape", [(1, 1), (2, 100)])
def test_processed_probs_top_p_min_p_top_k_shapes(logits_shape):
    llama = _DummyLlama()
    torch.manual_seed(0)
    logits = torch.randn(logits_shape)

    probs, top_indices = llama.processed_probs(
        logits,
        temperature=0.2,
        top_k=64,
        top_p=0.95,
        min_p=0.05,
    )

    expected_width = min(64, logits_shape[-1])
    assert probs.shape == (logits_shape[0], expected_width)
    assert top_indices is not None
    assert top_indices.shape == probs.shape
    assert torch.allclose(probs.sum(dim=-1), torch.ones(logits_shape[0]))
