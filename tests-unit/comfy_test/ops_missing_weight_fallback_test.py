import torch

import comfy.ops as ops


def _enable_aimdo_lazy(monkeypatch):
    monkeypatch.setattr(ops.comfy.memory_management, "aimdo_enabled", True, raising=False)


def test_lazy_embedding_missing_weight_reports_and_materializes(monkeypatch):
    _enable_aimdo_lazy(monkeypatch)
    emb = ops.disable_weight_init.Embedding(100, 16)

    result = emb.load_state_dict({}, strict=False)

    assert "weight" in result.missing_keys
    assert not emb.weight.is_meta
    out = emb(torch.tensor([0, 1]))
    assert out.device.type != "meta"
    assert tuple(out.shape) == (2, 16)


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
