import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.lora  # noqa: E402


def _tucker_conv_lokr():
    torch.manual_seed(0)
    rank, alpha = 2, 1.5
    w1 = torch.randn(2, 3)
    w2_a = torch.randn(rank, 4)
    w2_b = torch.randn(rank, 6)
    t2 = torch.randn(rank, rank, 3, 3)
    lora = {
        "lycoris_conv.alpha": torch.tensor(alpha),
        "lycoris_conv.lokr_w1": w1,
        "lycoris_conv.lokr_w2_a": w2_a,
        "lycoris_conv.lokr_w2_b": w2_b,
        "lycoris_conv.lokr_t2": t2,
    }
    adapter = comfy.lora.load_lora(lora, {"lycoris_conv": "conv.weight"})["conv.weight"]
    weight = torch.randn(8, 18, 3, 3)

    # LyCORIS rebuild_tucker and make_kron
    w2 = torch.einsum("i j ..., i p, j r -> p r ...", t2, w2_a, w2_b)
    expected = weight + alpha / rank * torch.kron(w1[:, :, None, None], w2.contiguous())
    return adapter, weight, expected


def test_lokr_tucker_conv_is_merged():
    adapter, weight, expected = _tucker_conv_lokr()
    merged = comfy.lora.calculate_weight([(1.0, adapter, 1.0, None, None)], weight.clone(), "conv.weight")
    torch.testing.assert_close(merged, expected)


def test_lokr_tucker_conv_trains_from_loaded_weights():
    adapter, weight, expected = _tucker_conv_lokr()
    torch.testing.assert_close(adapter.to_train()(weight).detach(), expected)
