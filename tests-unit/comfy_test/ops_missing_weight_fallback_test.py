import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.ops as ops  # noqa: E402


def _enable_aimdo_lazy(monkeypatch):
    monkeypatch.setattr(ops.comfy.memory_management, "aimdo_enabled", True, raising=False)


def test_lazy_embedding_missing_weight_reports_and_materializes(monkeypatch):
    _enable_aimdo_lazy(monkeypatch)
    emb = ops.disable_weight_init.Embedding(100, 16, dtype=torch.bfloat16)

    result = emb.load_state_dict({}, strict=False)

    assert "weight" in result.missing_keys
    assert not emb.weight.is_meta
    assert emb.weight.dtype == torch.bfloat16
    out = emb(torch.tensor([0, 1]))
    assert out.device.type != "meta"
    assert tuple(out.shape) == (2, 16)


def test_lazy_embedding_keeps_file_backed_meta_weight(monkeypatch):
    _enable_aimdo_lazy(monkeypatch)
    emb = ops.disable_weight_init.Embedding(100, 16)
    backed = torch.empty((100, 16), dtype=torch.float32, device="meta")
    backed.untyped_storage()._comfy_tensor_file_slice = object()

    result = emb.load_state_dict({"weight": backed}, strict=False, assign=True)

    assert list(result.missing_keys) == []
    assert emb.weight.is_meta
    assert hasattr(emb.weight.untyped_storage(), "_comfy_tensor_file_slice")


def test_moe_experts_missing_weight_loads_bias_and_reports_missing():
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, False, [])
    experts = mpo.MoEExperts(2, 4, 8, bias=True)
    bias = torch.ones((2, 8))

    result = experts.load_state_dict({"bias": bias}, strict=False)

    assert list(result.missing_keys) == ["weight"]
    assert experts.weight is None
    assert torch.equal(experts.bias, bias)


def test_load_quantized_module_missing_weight_still_loads_bias():
    class DummyQuantModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.factory_kwargs = {"device": None, "dtype": torch.bfloat16}
            self._disabled_formats = set()
            self.register_parameter("weight", None)
            self.bias = torch.nn.Parameter(torch.full((4,), 999.0))

        def _load_from_state_dict(self, *args):
            ops._load_quantized_module(
                self,
                super()._load_from_state_dict,
                *args,
                load_extra_params=False,
            )

    sd = {"bias": torch.tensor([1.0, 2.0, 3.0, 4.0])}

    m = DummyQuantModule()
    result = m.load_state_dict(sd, strict=False)

    assert list(result.missing_keys) == ["weight"]
    assert list(result.unexpected_keys) == []
    assert m.weight is None
    assert torch.equal(m.bias, torch.tensor([1.0, 2.0, 3.0, 4.0]))

    # With strict=True, load_state_dict must raise RuntimeError for missing weight.
    try:
        DummyQuantModule().load_state_dict(sd, strict=True)
    except RuntimeError as e:
        assert "weight" in str(e)
    else:
        raise AssertionError("strict=True should raise RuntimeError on missing weight")
