import weakref
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.sd as sd  # noqa: E402
from comfy import model_management as mm  # noqa: E402
from comfy import model_prefetch  # noqa: E402
from comfy.ldm.wan.vae import WanVAE  # noqa: E402


SHAPE = (1, 16, 1, 572, 572)
LEGACY = 92_135_014_400
OPTIMISTIC = 62_819_328_000
RESERVE = 419_430_400


@pytest.fixture
def vae(monkeypatch):
    v = sd.VAE(no_init=True)
    v.first_stage_model = WanVAE.__new__(WanVAE)
    torch.nn.Module.__init__(v.first_stage_model)
    v.device = torch.device("cuda:0")
    v.output_device = torch.device("cpu")
    v.vae_dtype = torch.bfloat16
    v.latent_dim = 3
    v.upscale_ratio = (lambda a: max(0, a * 4 - 3), 8, 8)
    v.extra_1d_channel = None
    v.handles_tiling = False
    v.disable_offload = False
    v.patcher = Mock()
    v.patcher.is_dynamic.return_value = False
    v.patcher.current_loaded_device.return_value = v.device
    v.patcher.loaded_size.return_value = 256_000_000
    v.patcher.model_size.return_value = 256_000_000
    v.patcher.get_free_memory.return_value = 95_000_000_000
    v.memory_used_decode = lambda shape, dtype: (
        (2200 if shape[2] <= 4 else 7000)
        * shape[3] * shape[4] * 64 * mm.dtype_size(dtype)
    )
    monkeypatch.setattr(mm, "is_nvidia", lambda: True)
    monkeypatch.setattr(mm, "DISABLE_SMART_MEMORY", False)
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 67_000_000_000)
    monkeypatch.setattr(mm, "extra_reserved_memory", lambda: RESERVE)
    monkeypatch.setattr(mm, "minimum_inference_memory", lambda: 1_300_000_000)
    monkeypatch.setattr(mm, "cuda_device_context", lambda device: nullcontext())
    monkeypatch.setattr(mm, "soft_empty_cache", Mock())
    return v


def test_resident_budget(vae):
    assert vae.memory_used_decode(SHAPE, vae.vae_dtype) == LEGACY
    assert vae._resident_wan_decode_memory(SHAPE, LEGACY) == (OPTIMISTIC, 67_000_000_000)


@pytest.mark.parametrize("free,expected", [
    (OPTIMISTIC + RESERVE - 1, None),
    (OPTIMISTIC + RESERVE, OPTIMISTIC),
    (LEGACY + RESERVE - 1, OPTIMISTIC),
    (LEGACY + RESERVE, None),
])
def test_free_memory_boundaries(vae, monkeypatch, free, expected):
    monkeypatch.setattr(mm, "get_free_memory", lambda device: free)
    attempt = vae._resident_wan_decode_memory(SHAPE, LEGACY)
    assert attempt == (None if expected is None else (expected, free))


@pytest.mark.parametrize("shape", [
    (2, 16, 1, 572, 572),
    (1, 16, 2, 572, 572),
    (1, 16, 5, 572, 572),
    (1, 4, 1, 572, 572),
    (1, 16, 572, 572),
])
def test_excluded_shapes(vae, shape):
    assert vae._resident_wan_decode_memory(shape, LEGACY) is None


@pytest.mark.parametrize("case", [
    "cpu", "other_vae", "fp32", "dynamic", "offloaded", "partial",
    "smart_memory_disabled", "non_nvidia", "custom_estimate", "reliable",
])
def test_excluded_paths(vae, monkeypatch, case):
    memory = LEGACY
    if case == "cpu":
        vae.device = torch.device("cpu")
    elif case == "other_vae":
        vae.first_stage_model = torch.nn.Identity()
    elif case == "fp32":
        vae.vae_dtype = torch.float32
    elif case == "dynamic":
        vae.patcher.is_dynamic.return_value = True
    elif case == "offloaded":
        vae.patcher.current_loaded_device.return_value = torch.device("cpu")
    elif case == "partial":
        vae.patcher.loaded_size.return_value = 1
    elif case == "smart_memory_disabled":
        monkeypatch.setattr(mm, "DISABLE_SMART_MEMORY", True)
    elif case == "non_nvidia":
        monkeypatch.setattr(mm, "is_nvidia", lambda: False)
    elif case == "custom_estimate":
        memory = LEGACY - 1
    elif case == "reliable":
        vae.first_stage_model.comfy_decode_estimate_is_reliable = True
    assert vae._resident_wan_decode_memory(SHAPE, memory) is None


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_untiled_success(vae, dtype):
    vae.vae_dtype = dtype
    samples = torch.empty(SHAPE, device="meta")
    decoded = torch.randn(1, 3, 1, 4, 4)
    vae._decode_untiled = Mock(return_value=decoded)
    result = vae.decode(samples)
    vae._decode_untiled.assert_called_once_with(samples, {}, OPTIMISTIC)
    torch.testing.assert_close(result, decoded.movedim(1, -1), rtol=0, atol=0)
    mm.soft_empty_cache.assert_not_called()


def test_retry_full_frame_before_tiling(vae):
    samples = torch.empty(SHAPE, device="meta")
    decoded = torch.randn(1, 3, 1, 4, 4)
    budgets = []

    def attempt(samples_in, options, budget):
        budgets.append(budget)
        if budget == OPTIMISTIC:
            raise mm.OOM_EXCEPTION("simulated OOM")
        return decoded

    vae._decode_untiled = attempt
    vae.decode_tiled_3d = Mock(side_effect=AssertionError("unexpected tiling"))
    result = vae.decode(samples)
    assert budgets == [OPTIMISTIC, LEGACY]
    mm.soft_empty_cache.assert_called_once()
    torch.testing.assert_close(result, decoded.movedim(1, -1), rtol=0, atol=0)


def test_second_oom_preserves_tiled_fallback(vae, monkeypatch):
    samples = torch.empty(SHAPE, device="meta")
    decoded = torch.randn(1, 3, 1, 4, 4)
    vae._decode_untiled = Mock(side_effect=mm.OOM_EXCEPTION("simulated OOM"))
    vae.spacial_compression_decode = lambda: 8
    vae.decode_tiled_3d = Mock(return_value=decoded)
    monkeypatch.setattr(mm, "load_models_gpu", Mock())
    monkeypatch.setattr(mm, "get_total_memory", lambda device: 100_000_000_000)
    result = vae.decode(samples)
    assert [call.args[2] for call in vae._decode_untiled.call_args_list] == [OPTIMISTIC, LEGACY]
    vae.decode_tiled_3d.assert_called_once()
    torch.testing.assert_close(result, decoded.movedim(1, -1), rtol=0, atol=0)


def test_non_oom_is_not_retried(vae):
    samples = torch.empty(SHAPE, device="meta")
    vae._decode_untiled = Mock(side_effect=ValueError("invalid input"))
    with pytest.raises(ValueError, match="invalid input"):
        vae.decode(samples)
    vae._decode_untiled.assert_called_once_with(samples, {}, OPTIMISTIC)
    mm.soft_empty_cache.assert_not_called()


def test_normal_admission_unchanged(vae, monkeypatch):
    monkeypatch.setattr(mm, "get_free_memory", lambda device: LEGACY + RESERVE)
    samples = torch.empty(SHAPE, device="meta")
    decoded = torch.randn(1, 3, 1, 4, 4)
    vae._decode_untiled = Mock(return_value=decoded)
    vae.decode(samples)
    vae._decode_untiled.assert_called_once_with(samples, {}, LEGACY)


def test_failed_trial_is_not_repeated_at_similar_free_memory(vae, monkeypatch):
    samples = torch.empty(SHAPE, device="meta")
    decoded = torch.randn(1, 3, 1, 4, 4)
    budgets = []

    def attempt(samples_in, options, budget):
        budgets.append(budget)
        if budget == OPTIMISTIC:
            raise mm.OOM_EXCEPTION("simulated OOM")
        return decoded

    vae._decode_untiled = attempt
    vae.decode(samples)
    # A small change in allocator headroom is not a reason to repeat an OOM.
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 67_000_000_001)
    vae.decode(samples)
    assert budgets == [OPTIMISTIC, LEGACY, LEGACY]

    # Materially more memory permits a new trial.
    monkeypatch.setattr(mm, "get_free_memory", lambda device: 69_000_000_000)
    vae.decode(samples)
    assert budgets == [OPTIMISTIC, LEGACY, LEGACY, OPTIMISTIC, LEGACY]


def test_failure_hint_is_geometry_and_dtype_specific(vae):
    vae._wan_decode_admission_failure = ((SHAPE, vae.vae_dtype, vae.device), 67_000_000_000)
    assert vae._resident_wan_decode_memory(SHAPE, LEGACY) is None
    other = (1, 16, 1, 286, 1144)
    assert vae._resident_wan_decode_memory(other, LEGACY) == (OPTIMISTIC, 67_000_000_000)
    vae.vae_dtype = torch.float16
    assert vae._resident_wan_decode_memory(SHAPE, LEGACY) == (OPTIMISTIC, 67_000_000_000)


def test_failed_decode_releases_attempt_tensors_before_full_retry(vae, monkeypatch):
    vae.device = torch.device("cpu")
    vae.vae_dtype = torch.float32
    vae.vae_output_dtype = lambda: torch.float32
    vae.memory_used_decode = lambda shape, dtype: LEGACY
    vae._resident_wan_decode_memory = lambda shape, memory: (OPTIMISTIC, 67_000_000_000)
    vae.process_output = lambda image: image.add_(1).div_(2).clamp_(0, 1)
    loads = []
    failed_tensors = []

    def load(models, memory_required, force_full_load):
        if loads:
            assert failed_tensors[0]() is None
        loads.append(memory_required)

    def decode(z):
        if len(loads) == 1:
            temporary = z.clone()
            failed_tensors.append(weakref.ref(temporary))
            raise mm.OOM_EXCEPTION("simulated decoder OOM")
        return z[:, :3] + 0.5

    monkeypatch.setattr(mm, "load_models_gpu", load)
    monkeypatch.setattr(model_prefetch, "pause_malloc_graph", nullcontext)
    vae.first_stage_model.decode = decode
    result = vae.decode(torch.zeros(1, 16, 1, 2, 2))
    assert loads == [OPTIMISTIC, LEGACY]
    torch.testing.assert_close(result, torch.full((1, 1, 2, 2, 3), 0.75), rtol=0, atol=0)


@pytest.mark.parametrize("chunked", [False, True])
def test_existing_decode_batch_and_output_contract(vae, monkeypatch, chunked):
    calls = []

    class Decoder(torch.nn.Module):
        comfy_has_chunked_io = chunked

        def decode_output_shape(self, shape):
            return (shape[0], 3, *shape[2:])

        def decode(self, z, output_buffer=None):
            calls.append(z.shape[0])
            result = z[:, :3]
            if output_buffer is not None:
                output_buffer.copy_(result)
                return None
            return result

    vae.first_stage_model = Decoder()
    vae.device = torch.device("cpu")
    vae.vae_dtype = torch.float32
    vae.vae_output_dtype = lambda: torch.float32
    vae.memory_used_decode = lambda shape, dtype: 100
    vae.patcher.get_free_memory.return_value = 200
    vae.process_output = lambda image: image.add_(1).div_(2).clamp_(0, 1)
    monkeypatch.setattr(mm, "load_models_gpu", Mock())
    monkeypatch.setattr(model_prefetch, "pause_malloc_graph", nullcontext)
    samples = torch.linspace(-1, 1, 3 * 16 * 2 * 2).reshape(3, 16, 1, 2, 2)
    original = samples.clone()
    result = vae.decode(samples)
    assert calls == [2, 1]
    mm.load_models_gpu.assert_called_once_with([vae.patcher], memory_required=100, force_full_load=False)
    torch.testing.assert_close(result, ((original[:, :3] + 1) / 2).movedim(1, -1), rtol=0, atol=0)
    torch.testing.assert_close(samples, original, rtol=0, atol=0)
