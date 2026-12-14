import pytest
import torch

import comfy.ldm.modules.attention as attention_mod
import comfy.ldm.modules.diffusionmodules.model as vae_model_mod
import comfy.model_management as mm

GB = 1024**3


@pytest.fixture(autouse=True)
def default_env(monkeypatch):
    monkeypatch.delenv("COMFY_MPS_SDPA_MEM", raising=False)
    monkeypatch.delenv("COMFY_MPS_SDPA_BUDGET_MB", raising=False)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 32 * GB)


@pytest.fixture
def sub_quad_calls(monkeypatch):
    calls = []
    real = attention_mod.efficient_dot_product_attention

    def spy(query, key_t, value, **kwargs):
        calls.append((query.shape[1], kwargs["query_chunk_size"], kwargs["kv_chunk_size"]))
        return real(query, key_t, value, **kwargs)

    monkeypatch.setattr(attention_mod, "efficient_dot_product_attention", spy)
    return calls


@pytest.fixture
def tiny_budget(monkeypatch):
    monkeypatch.setenv("COMFY_MPS_SDPA_BUDGET_MB", "0")
    monkeypatch.setattr(attention_mod, "_MPS_SDPA_MIN_SWITCH_BUDGET_BYTES", 1)


def use_sub_quad(b, h, seq, dim_head, mask=None):
    q = torch.empty(b, h, seq, dim_head)
    return attention_mod._mps_sdpa_use_sub_quad(q, q, mask)


def test_fused_head_dim_stays_on_sdpa():
    # 24 heads x 9728 tokens would be 27 GB on the math path, but head_dim <= 256 is fused.
    assert use_sub_quad(1, 24, 9728, 128) is False
    assert use_sub_quad(1, 1, 16384, 256) is False


def test_under_budget_stays_on_sdpa():
    # 4096^2 * 12 bytes = 192 MiB
    assert use_sub_quad(1, 1, 4096, 512) is False


def test_over_budget_head_dim_512_switches():
    # VAE mid block at 1024x1024: 16384^2 * 12 bytes = 3 GiB
    assert use_sub_quad(1, 1, 16384, 512) is True
    assert use_sub_quad(1, 1, 16384, 257) is True


def test_masked_call_stays_on_sdpa():
    mask = torch.zeros(1, 1, 1, 16384)
    assert use_sub_quad(1, 1, 16384, 512, mask=mask) is False


@pytest.mark.parametrize("value", ["off", "0", "false", "no", " OFF "])
def test_opt_out_env(value, monkeypatch):
    monkeypatch.setenv("COMFY_MPS_SDPA_MEM", value)
    assert use_sub_quad(1, 1, 16384, 512) is False


def test_switch_env_is_default(monkeypatch):
    monkeypatch.setenv("COMFY_MPS_SDPA_MEM", "switch")
    assert use_sub_quad(1, 1, 16384, 512) is True


def test_budget_env(monkeypatch):
    monkeypatch.setenv("COMFY_MPS_SDPA_BUDGET_MB", "4096")
    assert use_sub_quad(1, 1, 16384, 512) is False
    monkeypatch.setenv("COMFY_MPS_SDPA_BUDGET_MB", "128")
    assert use_sub_quad(1, 1, 4096, 512) is True


def test_budget_capped_by_free_memory_with_floor(monkeypatch):
    # 2 GiB free -> 512 MiB budget; 8192^2 * 12 bytes = 768 MiB
    assert use_sub_quad(1, 1, 8192, 512) is False
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 2 * GB)
    assert use_sub_quad(1, 1, 8192, 512) is True
    # no free memory -> 64 MiB floor; 2048^2 * 12 bytes = 48 MiB
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 0)
    assert use_sub_quad(1, 1, 2048, 512) is False


@pytest.mark.parametrize("free_memory", [32 * GB, 1024**2])
def test_sub_quad_matches_sdpa(free_memory, monkeypatch, tiny_budget, sub_quad_calls):
    torch.manual_seed(0)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: free_memory)
    q = torch.randn(1, 1, 700, 512) * 0.1
    k = torch.randn(1, 1, 700, 512) * 0.1
    v = torch.randn(1, 1, 700, 512)

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    got = attention_mod.mps_scaled_dot_product_attention(q, k, v)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
    # plenty of memory: one kv chunk; almost none: 512-row query chunks with sqrt kv chunking
    assert sub_quad_calls == [(700, 4096, 700) if free_memory > GB else (700, 512, None)]


def test_sub_quad_matches_sdpa_with_scale_and_gqa(tiny_budget, sub_quad_calls):
    torch.manual_seed(1)
    q = torch.randn(2, 4, 96, 512) * 0.1
    k = torch.randn(2, 2, 80, 512) * 0.1
    v = torch.randn(2, 2, 80, 512)
    sdpa_extra = {"scale": 0.05, "enable_gqa": True}

    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, **sdpa_extra)
    got = attention_mod.mps_scaled_dot_product_attention(q, k, v, sdpa_extra=sdpa_extra)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
    assert len(sub_quad_calls) == 1


def test_fused_and_opted_out_calls_use_sdpa(monkeypatch, tiny_budget, sub_quad_calls):
    torch.manual_seed(2)
    q = torch.randn(1, 4, 64, 64)
    assert torch.equal(attention_mod.mps_scaled_dot_product_attention(q, q, q), torch.nn.functional.scaled_dot_product_attention(q, q, q))

    q = torch.randn(1, 1, 64, 512)
    monkeypatch.setenv("COMFY_MPS_SDPA_MEM", "off")
    assert torch.equal(attention_mod.mps_scaled_dot_product_attention(q, q, q), torch.nn.functional.scaled_dot_product_attention(q, q, q))
    assert sub_quad_calls == []


def test_non_mps_devices_never_switch(tiny_budget, sub_quad_calls):
    torch.manual_seed(3)
    q = torch.randn(1, 1, 64, 512)
    ref = torch.nn.functional.scaled_dot_product_attention(q, q, q)
    assert torch.equal(attention_mod.attention_pytorch(q, q, q, 1, skip_reshape=True, skip_output_reshape=True), ref)

    x = torch.randn(1, 512, 8, 8)
    vae_model_mod.pytorch_attention(x, x, x)
    assert sub_quad_calls == []


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_vae_pytorch_attention_mps_switch_matches_sdpa(monkeypatch, tiny_budget, sub_quad_calls):
    torch.manual_seed(4)
    q = torch.randn(1, 512, 32, 32, device="mps", dtype=torch.float16) * 0.1
    k = torch.randn(1, 512, 32, 32, device="mps", dtype=torch.float16) * 0.1
    v = torch.randn(1, 512, 32, 32, device="mps", dtype=torch.float16)

    got = vae_model_mod.pytorch_attention(q, k, v)
    assert len(sub_quad_calls) == 1
    monkeypatch.setenv("COMFY_MPS_SDPA_MEM", "off")
    ref = vae_model_mod.pytorch_attention(q, k, v)
    assert len(sub_quad_calls) == 1
    assert got.dtype == ref.dtype
    assert torch.allclose(got, ref, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_attention_pytorch_mps_fused_shape_never_switches(tiny_budget, sub_quad_calls):
    q = torch.randn(1, 4, 128, 64, device="mps", dtype=torch.float16)
    attention_mod.attention_pytorch(q, q, q, 4, skip_reshape=True, skip_output_reshape=True)
    assert sub_quad_calls == []
