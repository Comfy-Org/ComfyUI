import sys
import threading
import time
import uuid

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.multigpu
import comfy.sd
import comfy.utils
from comfy_extras import nodes_model_advanced, nodes_multigpu


class FakeVAEPatcher:
    def __init__(self, model, load_device, clone_base_uuid=None, patches_uuid=None, has_init=True):
        self.model = model
        self.load_device = load_device
        self.offload_device = torch.device("cpu")
        self.clone_base_uuid = clone_base_uuid or uuid.uuid4()
        self.patches_uuid = patches_uuid or uuid.uuid4()
        self.is_multigpu_base_clone = False
        self.cached_patcher_init = (lambda: None, ()) if has_init else None
        self.object_patches = {}
        self.patches = {}
        self.pre_run_calls = 0
        self.cleanup_calls = 0

    def is_dynamic(self):
        return False

    def clone(self, disable_dynamic=False):
        c = FakeVAEPatcher(
            self.model,
            self.load_device,
            clone_base_uuid=self.clone_base_uuid,
            patches_uuid=self.patches_uuid,
            has_init=self.cached_patcher_init is not None,
        )
        c.offload_device = self.offload_device
        c.is_multigpu_base_clone = self.is_multigpu_base_clone
        c.object_patches = dict(self.object_patches)
        c.patches = dict(self.patches)
        return c

    def deepclone_multigpu(self, new_load_device=None):
        if self.cached_patcher_init is None:
            raise RuntimeError("cached_patcher_init is not initialized")
        cloned_model = FakeVAEModel(scale=self.model.scale, temporal_scale=self.model.temporal_scale)
        c = FakeVAEPatcher(
            cloned_model,
            new_load_device or self.load_device,
            clone_base_uuid=self.clone_base_uuid,
            patches_uuid=self.patches_uuid,
            has_init=True,
        )
        c.object_patches = dict(self.object_patches)
        c.patches = dict(self.patches)
        return c

    def set_model_compute_dtype(self, dtype):
        self.object_patches["manual_cast_dtype"] = dtype
        self.patches_uuid = uuid.uuid4()

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        self.patches.update(patches)
        self.patches_uuid = uuid.uuid4()

    def get_free_memory(self, dev=None):
        return 16 * 1024 ** 3

    def pre_run(self):
        self.pre_run_calls += 1
        if hasattr(self.model, "current_patcher"):
            self.model.current_patcher = self

    def cleanup(self):
        self.cleanup_calls += 1
        if hasattr(self.model, "current_patcher"):
            self.model.current_patcher = None


class FakeVAEModel(torch.nn.Module):
    def __init__(self, scale=2, temporal_scale=1):
        super().__init__()
        self.scale = scale
        self.temporal_scale = temporal_scale
        self.current_patcher = None
        self.seen_devices = []

    def decode(self, z):
        self.seen_devices.append(z.device)
        out = z[:, :1].mean(dim=1, keepdim=True).repeat(1, 3, *([1] * (z.ndim - 2)))
        if z.ndim == 5:
            return out.repeat_interleave(self.temporal_scale, dim=2).repeat_interleave(self.scale, dim=3).repeat_interleave(self.scale, dim=4).float().clone()
        return out.repeat_interleave(self.scale, dim=2).repeat_interleave(self.scale, dim=3).float().clone()

    def encode(self, x):
        self.seen_devices.append(x.device)
        if x.ndim == 5:
            return x[:, :1, ::self.temporal_scale, ::self.scale, ::self.scale].repeat(1, 4, 1, 1, 1).float().clone()
        return x[:, :1, ::self.scale, ::self.scale].repeat(1, 4, 1, 1).float().clone()


def make_fake_vae(load_device, has_init=True, temporal=False):
    vae = comfy.sd.VAE(no_init=True)
    model = FakeVAEModel(scale=2, temporal_scale=2 if temporal else 1)
    vae.patcher = FakeVAEPatcher(model, load_device, has_init=has_init)
    vae.first_stage_model = model
    vae.first_stage_model.current_patcher = vae.patcher
    vae.device = load_device
    vae.vae_dtype = torch.float32
    vae.output_device = torch.device("cpu")
    vae.working_dtypes = [torch.float16, torch.float32]
    vae.disable_offload = False
    vae.not_video = False
    vae.size = 1024
    vae.latent_channels = 4
    vae.output_channels = 3
    vae.latent_dim = 3 if temporal else 2
    vae.downscale_ratio = (lambda a: a // 2, 2, 2) if temporal else 2
    vae.upscale_ratio = (lambda a: a * 2, 2, 2) if temporal else 2
    vae.downscale_index_formula = (2, 2, 2) if temporal else None
    vae.upscale_index_formula = (2, 2, 2) if temporal else None
    vae.extra_1d_channel = None
    vae.crop_input = False
    vae.handles_tiling = False
    vae.format_encoded = None
    vae.audio_sample_rate = 44100
    vae.pad_channel_value = None
    vae.process_input = lambda image: image * 2.0 - 1.0
    vae.process_output = lambda image: image
    vae.memory_used_encode = lambda shape, dtype: 1024
    vae.memory_used_decode = lambda shape, dtype: 1024
    vae.multigpu_clones = {}
    return vae


def test_map_ordered_preserves_order_and_handles_asymmetric_workers(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)

    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    pool = comfy.multigpu.MultiGPUThreadPool([d0, d1])
    try:
        items = list(range(8))

        def slow_first(x):
            if x == 0:
                time.sleep(0.05)
            return x * 10

        def fast(x):
            return x * 10

        results = list(pool.map_ordered(items, {d0: slow_first, d1: fast}, max_in_flight=4))
        assert results == [x * 10 for x in items]

        def fail_on_three(x):
            if x == 3:
                raise ValueError("boom")
            return x

        with pytest.raises(ValueError, match="boom"):
            list(pool.map_ordered(items, {d0: fail_on_three, d1: fail_on_three}))

        # Pool remains usable after a worker error.
        assert list(pool.map_ordered([1, 2], {d0: fast, d1: fast})) == [10, 20]
    finally:
        pool.shutdown()


def test_tiled_scale_multidim_multigpu_matches_single_device_1d_2d_3d(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)

    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")

    # 1D non-integer scale with edge clipping
    s_1d = torch.linspace(0.1, 1.1, 11).reshape(1, 1, 11)
    fn_1d = lambda a: a.repeat(1, 1, 1)[:, :, :round(a.shape[-1] * 1.1)]
    expected_1d = comfy.utils.tiled_scale_multidim(s_1d, fn_1d, tile=(5,), overlap=2, upscale_amount=1.1, out_channels=1)
    actual_1d = comfy.multigpu.tiled_scale_multidim_multigpu(s_1d, {d0: fn_1d, d1: fn_1d}, tile=(5,), overlap=2, upscale_amount=1.1, out_channels=1)
    torch.testing.assert_close(actual_1d, expected_1d, rtol=0, atol=0)

    # 2D
    s_2d = torch.randn(1, 4, 18, 20)
    fn_2d = lambda a: a[:, :3].repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
    expected_2d = comfy.utils.tiled_scale_multidim(s_2d, fn_2d, tile=(8, 8), overlap=2, upscale_amount=2, out_channels=3)
    actual_2d = comfy.multigpu.tiled_scale_multidim_multigpu(s_2d, {d0: fn_2d, d1: fn_2d}, tile=(8, 8), overlap=2, upscale_amount=2, out_channels=3)
    torch.testing.assert_close(actual_2d, expected_2d, rtol=0, atol=0)

    # 3D with callable temporal upscale formula
    s_3d = torch.randn(1, 4, 7, 14, 14)
    up_t = lambda a: a * 2
    fn_3d = lambda a: a[:, :3].repeat_interleave(2, dim=2).repeat_interleave(2, dim=3).repeat_interleave(2, dim=4)
    expected_3d = comfy.utils.tiled_scale_multidim(s_3d, fn_3d, tile=(4, 6, 6), overlap=(1, 2, 2), upscale_amount=(up_t, 2, 2), index_formulas=(2, 2, 2), out_channels=3)
    actual_3d = comfy.multigpu.tiled_scale_multidim_multigpu(s_3d, {d0: fn_3d, d1: fn_3d}, tile=(4, 6, 6), overlap=(1, 2, 2), upscale_amount=(up_t, 2, 2), index_formulas=(2, 2, 2), out_channels=3)
    torch.testing.assert_close(actual_3d, expected_3d, rtol=0, atol=0)


def test_multigpu_vae_node_and_device_composition(monkeypatch):
    d0 = torch.device("cuda", 0)
    d1 = torch.device("cuda", 1)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)

    schema = nodes_multigpu.MultiGPUVAESplitNode.define_schema()
    assert schema.node_id == "MultiGPUVAESplit"
    assert schema.display_name == "MultiGPU VAE Split"

    vae = make_fake_vae(d0, has_init=True)
    out_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]
    assert out_vae.device == d0
    assert list(out_vae.multigpu_clones.keys()) == [d1]
    assert out_vae.multigpu_clones[d1].patcher.is_multigpu_base_clone is True
    assert not vae.multigpu_clones

    # Lowering max_gpus=1 prunes clones
    pruned = nodes_multigpu.MultiGPUVAESplitNode.execute(out_vae, max_gpus=1).result[0]
    assert pruned.multigpu_clones == {}

    # reuse_loaded=True reuses already-loaded multigpu clone
    existing_clone_patcher = out_vae.multigpu_clones[d1].patcher
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [existing_clone_patcher])
    reused = comfy.multigpu.create_vae_multigpu_deepclones(vae, max_gpus=2, reuse_loaded=True)
    assert reused.multigpu_clones[d1].patcher.model is existing_clone_patcher.model

    # VAEComputeDtype propagates to clones and keeps patcher matching; mismatched manual_cast_dtype / patches_uuid is not reused
    dt_vae = nodes_model_advanced.VAEComputeDtype.execute(out_vae, "fp16").result[0]
    assert dt_vae.vae_dtype == torch.float16
    assert dt_vae._has_multigpu_clones() is True
    assert dt_vae.multigpu_clones[d1].vae_dtype == torch.float16
    assert dt_vae.multigpu_clones[d1].patcher.object_patches["manual_cast_dtype"] == torch.float16
    assert dt_vae.multigpu_clones[d1].patcher.patches_uuid == dt_vae.patcher.patches_uuid

    fp16_clone_patcher = dt_vae.multigpu_clones[d1].patcher
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [fp16_clone_patcher])
    no_cast_reused = comfy.multigpu.create_vae_multigpu_deepclones(vae, max_gpus=2, reuse_loaded=True)
    assert no_cast_reused.multigpu_clones[d1].patcher.model is not fp16_clone_patcher.model
    assert no_cast_reused.multigpu_clones[d1].patcher.object_patches.get("manual_cast_dtype") is None

    patched_clone_patcher = existing_clone_patcher.clone()
    patched_clone_patcher.add_patches({"encoder.weight": (torch.ones(1),)})
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [patched_clone_patcher])
    unpatched_reused = comfy.multigpu.create_vae_multigpu_deepclones(vae, max_gpus=2, reuse_loaded=True)
    assert unpatched_reused.multigpu_clones[d1].patcher.patches_uuid == vae.patcher.patches_uuid
    assert unpatched_reused.multigpu_clones[d1].patcher.patches_uuid != patched_clone_patcher.patches_uuid

    # VAEComputeDtype before MultiGPUVAESplit preserves manual_cast_dtype and patches_uuid match
    pre_dt_vae = nodes_model_advanced.VAEComputeDtype.execute(vae, "fp16").result[0]
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    split_after_dt = nodes_multigpu.MultiGPUVAESplitNode.execute(pre_dt_vae, max_gpus=2).result[0]
    assert split_after_dt._has_multigpu_clones() is True
    assert split_after_dt.multigpu_clones[d1].vae_dtype == torch.float16
    assert split_after_dt.multigpu_clones[d1].patcher.object_patches["manual_cast_dtype"] == torch.float16
    assert split_after_dt.multigpu_clones[d1].patcher.patches_uuid == split_after_dt.patcher.patches_uuid

    # Unsupported NPU/MLU backends are excluded
    for backend in ("npu", "mlu"):
        b0 = type("FakeDev", (), {"type": backend, "index": 0})()
        b1 = type("FakeDev", (), {"type": backend, "index": 1})()
        monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False, _b=(b0, b1): list(_b))
        excluded = comfy.multigpu.create_vae_multigpu_deepclones(make_fake_vae(b0, has_init=True), max_gpus=2)
        assert excluded.multigpu_clones == {}

    # Restore device list for subsequent checks
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])

    # --gpu-only keeps clone offload_device local to the clone's GPU instead of default GPU 0
    assert out_vae.multigpu_clones[d1].patcher.offload_device == torch.device("cpu")
    monkeypatch.setattr(comfy.model_management, "vae_offload_device", lambda: d0)
    gpu_only_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]
    assert gpu_only_vae.multigpu_clones[d1].patcher.offload_device == d1
    monkeypatch.undo()
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)

    # SelectVAEDeviceNode prunes colliding clone when primary moves to d1
    monkeypatch.setattr(nodes_multigpu.comfy.model_management, "resolve_gpu_device_option", lambda _: d1)
    moved = nodes_multigpu.SelectVAEDeviceNode.execute(out_vae, "gpu:1").result[0]
    assert moved.device == d1
    assert d1 not in moved.multigpu_clones

    # Missing cached_patcher_init falls back cleanly
    no_init_vae = make_fake_vae(d0, has_init=False)
    fallback = nodes_multigpu.MultiGPUVAESplitNode.execute(no_init_vae, max_gpus=2).result[0]
    assert fallback.multigpu_clones == {}

    # Invalid VAE (checkpoint without VAE) propagates invalid-VAE RuntimeError instead of AttributeError
    invalid_vae = comfy.sd.VAE(no_init=True)
    invalid_vae.first_stage_model = None
    with pytest.raises(RuntimeError, match="VAE is invalid"):
        nodes_multigpu.MultiGPUVAESplitNode.execute(invalid_vae, max_gpus=2)


def test_vae_decode_and_encode_multigpu_paths(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)

    loaded_batches = []
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: loaded_batches.append([m.load_device for m in models]))

    # 2D tiled decode + B>1 untiled decode/encode
    vae = make_fake_vae(d0, has_init=True, temporal=False)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]

    latents_2d = torch.randn(1, 4, 16, 16)
    expected_tiled = vae.decode_tiled(latents_2d, tile_x=8, tile_y=8, overlap=2)
    actual_tiled = mg_vae.decode_tiled(latents_2d, tile_x=8, tile_y=8, overlap=2)
    torch.testing.assert_close(actual_tiled, expected_tiled, rtol=0, atol=0)
    assert loaded_batches[-1] == [d0, d1]
    assert mg_vae.patcher.pre_run_calls == 1 and mg_vae.patcher.cleanup_calls == 1
    assert mg_vae.multigpu_clones[d1].patcher.pre_run_calls == 1 and mg_vae.multigpu_clones[d1].patcher.cleanup_calls == 1
    assert mg_vae.first_stage_model.current_patcher is mg_vae.patcher
    assert mg_vae.multigpu_clones[d1].first_stage_model.current_patcher is mg_vae.multigpu_clones[d1].patcher

    # B > 1 untiled decode & encode
    latents_b = torch.randn(4, 4, 8, 8)
    expected_dec = vae.decode(latents_b)
    actual_dec = mg_vae.decode(latents_b)
    torch.testing.assert_close(actual_dec, expected_dec, rtol=0, atol=0)

    imgs_b = torch.randn(4, 16, 16, 3)
    expected_enc = vae.encode(imgs_b)
    actual_enc = mg_vae.encode(imgs_b)
    torch.testing.assert_close(actual_enc, expected_enc, rtol=0, atol=0)

    # 3D tiled decode
    vae_3d = make_fake_vae(d0, has_init=True, temporal=True)
    mg_vae_3d = nodes_multigpu.MultiGPUVAESplitNode.execute(vae_3d, max_gpus=2).result[0]
    latents_3d = torch.randn(1, 4, 6, 12, 12)
    expected_3d = vae_3d.decode_tiled(latents_3d, tile_t=4, tile_x=6, tile_y=6, overlap=2)
    actual_3d = mg_vae_3d.decode_tiled(latents_3d, tile_t=4, tile_x=6, tile_y=6, overlap=2)
    torch.testing.assert_close(actual_3d, expected_3d, rtol=0, atol=0)


def test_map_ordered_propagates_worker_startup_and_sync_errors(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")

    def fail_init(dev):
        raise RuntimeError(f"init failed on {dev}")

    monkeypatch.setattr(comfy.model_management, "set_torch_device", fail_init)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    pool = comfy.multigpu.MultiGPUThreadPool([d0, d1])
    try:
        with pytest.raises(RuntimeError, match="init failed"):
            list(pool.map_ordered([1, 2], {d0: lambda x: x, d1: lambda x: x}))
    finally:
        pool.shutdown()

    # Post-item synchronize() error must propagate through zip(map_ordered, ranges)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)

    def fail_sync():
        raise RuntimeError("async sync failure")

    monkeypatch.setattr(comfy.model_management, "synchronize", fail_sync)
    vae = make_fake_vae(d0, has_init=True)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]
    with pytest.raises(RuntimeError, match="async sync failure"):
        mg_vae.decode(torch.randn(2, 4, 8, 8))


def test_batch_decode_chunked_io_uses_output_buffer_slices(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)

    seen_buffers = []

    class ChunkedFakeVAEModel(FakeVAEModel):
        comfy_has_chunked_io = True

        def decode_output_shape(self, shape, **kwargs):
            return (shape[0], 3, shape[2] * self.scale, shape[3] * self.scale)

        def decode(self, z, output_buffer=None, **kwargs):
            seen_buffers.append((z.shape[0], output_buffer is not None, None if output_buffer is None else tuple(output_buffer.shape)))
            out = super().decode(z)
            if output_buffer is not None:
                output_buffer.copy_(out)
                return output_buffer
            return out

    class ChunkedFakeVAEPatcher(FakeVAEPatcher):
        def clone(self, disable_dynamic=False):
            c = ChunkedFakeVAEPatcher(
                self.model,
                self.load_device,
                clone_base_uuid=self.clone_base_uuid,
                patches_uuid=self.patches_uuid,
                has_init=self.cached_patcher_init is not None,
            )
            c.offload_device = self.offload_device
            c.is_multigpu_base_clone = self.is_multigpu_base_clone
            c.object_patches = dict(self.object_patches)
            c.patches = dict(self.patches)
            return c

        def deepclone_multigpu(self, new_load_device=None):
            c = ChunkedFakeVAEPatcher(
                ChunkedFakeVAEModel(scale=2, temporal_scale=1),
                new_load_device or self.load_device,
                clone_base_uuid=self.clone_base_uuid,
                patches_uuid=self.patches_uuid,
                has_init=True,
            )
            c.object_patches = dict(self.object_patches)
            c.patches = dict(self.patches)
            return c

    def _make_chunked_vae():
        v = make_fake_vae(d0, has_init=True)
        m = ChunkedFakeVAEModel(scale=2, temporal_scale=1)
        v.patcher = ChunkedFakeVAEPatcher(m, d0, clone_base_uuid=v.patcher.clone_base_uuid, has_init=True)
        m.current_patcher = v.patcher
        v.first_stage_model = m
        return v

    vae = _make_chunked_vae()
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]
    latents_b = torch.randn(4, 4, 8, 8)
    expected = vae.decode(latents_b)
    seen_buffers.clear()
    with torch.inference_mode():
        actual = mg_vae.decode(latents_b)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(seen_buffers) == 2
    assert all(has_buf and shape == (2, 3, 16, 16) for _, has_buf, shape in seen_buffers)


def test_create_multigpu_deepclones_reuses_loaded_diffusion_clone(monkeypatch):
    d0 = torch.device("cuda", 0)
    d1 = torch.device("cuda", 1)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])

    class FakeDiffusionPatcher:
        def __init__(self, load_device, clone_base_uuid):
            self.model = object()
            self.load_device = load_device
            self.clone_base_uuid = clone_base_uuid
            self.is_multigpu_base_clone = False
            self.additional_models = {}
            self.object_patches = {}
            self.model_options = {}

        def clone(self):
            c = FakeDiffusionPatcher(self.load_device, self.clone_base_uuid)
            c.model = self.model
            c.is_multigpu_base_clone = self.is_multigpu_base_clone
            c.additional_models = dict(self.additional_models)
            c.object_patches = dict(self.object_patches)
            c.model_options = dict(self.model_options)
            return c

        def get_additional_models_with_key(self, key):
            return list(self.additional_models.get(key, []))

        def set_additional_models(self, key, models):
            self.additional_models[key] = list(models)

        def match_multigpu_clones(self):
            pass

    base_uuid = uuid.uuid4()
    primary = FakeDiffusionPatcher(d0, base_uuid)
    loaded_secondary = FakeDiffusionPatcher(d1, base_uuid)
    loaded_secondary.is_multigpu_base_clone = True
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [loaded_secondary])

    out = comfy.multigpu.create_multigpu_deepclones(primary, max_gpus=2, reuse_loaded=True)
    clones = out.get_additional_models_with_key("multigpu")
    assert len(clones) == 1
    assert clones[0].model is loaded_secondary.model


def test_map_ordered_normal_completion_always_synchronizes(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)

    def delayed_sync():
        time.sleep(0.03)
        raise RuntimeError("delayed sync error")

    monkeypatch.setattr(comfy.model_management, "synchronize", delayed_sync)
    pool = comfy.multigpu.MultiGPUThreadPool([d0, d1])
    try:
        with pytest.raises(RuntimeError, match="delayed sync error"):
            list(pool.map_ordered([1, 2], {d0: lambda x: x, d1: lambda x: x}))
    finally:
        pool.shutdown()


def test_supir_temporary_patcher_swap_falls_back_to_primary_only(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)

    vae = make_fake_vae(d0, has_init=True)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]
    imgs_b = torch.randn(2, 16, 16, 3)

    orig_patcher = mg_vae.patcher
    mg_vae.patcher = orig_patcher.clone()
    mg_vae.patcher.add_patches({"encoder.weight": (torch.ones(1),)})
    try:
        assert mg_vae._has_multigpu_clones() is False
        mg_vae.encode(imgs_b)
        assert len(mg_vae.first_stage_model.seen_devices) == 1
        assert mg_vae.multigpu_clones[d1].first_stage_model.seen_devices == []
    finally:
        mg_vae.patcher = orig_patcher

    assert mg_vae._has_multigpu_clones() is True
    barrier = threading.Barrier(2, timeout=5.0)
    orig_primary_encode = mg_vae.first_stage_model.encode
    orig_secondary_encode = mg_vae.multigpu_clones[d1].first_stage_model.encode

    def _barrier_primary(x):
        barrier.wait()
        return orig_primary_encode(x)

    def _barrier_secondary(x):
        barrier.wait()
        return orig_secondary_encode(x)

    mg_vae.first_stage_model.encode = _barrier_primary
    mg_vae.multigpu_clones[d1].first_stage_model.encode = _barrier_secondary
    mg_vae.encode(imgs_b)
    assert len(mg_vae.multigpu_clones[d1].first_stage_model.seen_devices) == 1


def test_multigpu_session_pre_run_and_cleanup_error_handling(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)
    monkeypatch.setattr(comfy.model_management, "soft_empty_cache", lambda: None)

    # Partial pre_run failure cleans up the failing patcher and skips later un-entered patchers
    vae = make_fake_vae(d0, has_init=True)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]
    def failing_pre_run():
        mg_vae.patcher.pre_run_calls += 1
        raise RuntimeError("pre_run boom")
    mg_vae.patcher.pre_run = failing_pre_run

    with pytest.raises(RuntimeError, match="pre_run boom"):
        with mg_vae._multigpu_session(1024):
            pass
    assert mg_vae.patcher.cleanup_calls == 1
    assert mg_vae.multigpu_clones[d1].patcher.cleanup_calls == 0

    # Primary cleanup error still cleans secondary, restores current_patcher, and preserves OOM for tiled fallback
    vae2 = make_fake_vae(d0, has_init=True)
    mg_vae2 = nodes_multigpu.MultiGPUVAESplitNode.execute(vae2, max_gpus=2).result[0]
    def failing_cleanup():
        mg_vae2.patcher.cleanup_calls += 1
        mg_vae2.patcher.model.current_patcher = None
        raise RuntimeError("cleanup boom")
    mg_vae2.patcher.cleanup = failing_cleanup

    with pytest.raises(RuntimeError, match="cleanup boom"):
        with mg_vae2._multigpu_session(1024):
            pass
    assert mg_vae2.first_stage_model.current_patcher is mg_vae2.patcher
    assert mg_vae2.multigpu_clones[d1].patcher.cleanup_calls == 1

    # Earlier OOM inside decode triggers tiled fallback despite primary cleanup error
    mg_vae2.patcher.cleanup_calls = 0
    mg_vae2.multigpu_clones[d1].patcher.cleanup_calls = 0
    monkeypatch.setattr(comfy.model_management, "raise_non_oom", lambda e: (_ for _ in ()).throw(e) if "fake oom" not in str(e) else None)
    mg_vae2.first_stage_model.decode = lambda z: (_ for _ in ()).throw(RuntimeError("fake oom"))
    mg_vae2.multigpu_clones[d1].first_stage_model.decode = lambda z: (_ for _ in ()).throw(RuntimeError("fake oom"))
    tiled_called = []
    mg_vae2.decode_tiled_ = lambda samples: tiled_called.append(samples.shape) or torch.zeros(samples.shape[0], 3, 16, 16)
    out = mg_vae2.decode(torch.randn(2, 4, 8, 8))
    assert tiled_called == [(2, 4, 8, 8)]
    assert out.shape == (2, 16, 16, 3)


def test_decode_and_encode_tiled_3d_memory_estimate_axis_order(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)

    vae = make_fake_vae(d0, has_init=True, temporal=True)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]

    seen_decode_shapes = []
    seen_encode_shapes = []
    mg_vae.memory_used_decode = lambda shape, dtype: seen_decode_shapes.append(shape) or 1024
    mg_vae.memory_used_encode = lambda shape, dtype: seen_encode_shapes.append(shape) or 1024

    mg_vae.decode_tiled_3d(torch.randn(1, 4, 6, 16, 4), tile_t=4, tile_x=8, tile_y=2, overlap=(1, 2, 1))
    assert seen_decode_shapes == [(1, 4, 4, 8, 2)]

    mg_vae.encode_tiled_3d(torch.randn(1, 3, 6, 16, 4), tile_t=4, tile_x=8, tile_y=2, overlap=(1, 2, 1))
    assert seen_encode_shapes == [(1, 3, 4, 8, 2)]


def test_tiled_scale_multidim_multigpu_does_not_copy_full_input_to_cpu(monkeypatch):
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)

    d0 = torch.device("meta", 0)
    d1 = torch.device("meta", 1)
    fn = lambda a: torch.empty((a.shape[0], 3, a.shape[2] * 2, a.shape[3] * 2), device=a.device, dtype=a.dtype)

    map_calls = []
    orig_map_ordered = comfy.multigpu.MultiGPUThreadPool.map_ordered

    def tracked_map_ordered(self, items, device_fns, max_in_flight=None):
        map_calls.append(len(items))
        return orig_map_ordered(self, items, device_fns, max_in_flight=max_in_flight)

    monkeypatch.setattr(comfy.multigpu.MultiGPUThreadPool, "map_ordered", tracked_map_ordered)

    # Pass two indexed meta devices so neither call delegates to comfy.utils.tiled_scale_multidim
    single_meta = torch.empty((1, 4, 4, 4), device=d0)
    out_single = comfy.multigpu.tiled_scale_multidim_multigpu(single_meta, {d0: fn, d1: fn}, tile=(8, 8), overlap=2, upscale_amount=2, out_channels=3, output_device=d0)
    assert out_single.device.type == "meta" and out_single.shape == (1, 3, 8, 8)
    assert map_calls == []

    multi_meta = torch.empty((1, 4, 12, 12), device=d0)
    out_multi = comfy.multigpu.tiled_scale_multidim_multigpu(multi_meta, {d0: fn, d1: fn}, tile=(8, 8), overlap=2, upscale_amount=2, out_channels=3, output_device=d0)
    assert out_multi.device.type == "meta" and out_multi.shape == (1, 3, 24, 24)
    assert len(map_calls) == 1 and map_calls[0] > 1


def test_2d_tiled_memory_estimate_matches_actual_layouts(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    monkeypatch.setattr(comfy.model_management, "load_models_gpu", lambda models, **kwargs: None)

    vae = make_fake_vae(d0, has_init=True)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]

    seen_decode = []
    seen_encode = []
    mg_vae.memory_used_decode = lambda shape, dtype: seen_decode.append(shape) or 1024
    mg_vae.memory_used_encode = lambda shape, dtype: seen_encode.append(shape) or 1024

    mg_vae.decode_tiled_(torch.randn(1, 4, 32, 32), tile_x=8, tile_y=8, overlap=2)
    assert set(seen_decode) == {(1, 4, 16, 4), (1, 4, 4, 16), (1, 4, 8, 8)}

    mg_vae.encode_tiled_(torch.randn(1, 3, 32, 32), tile_x=8, tile_y=8, overlap=2)
    assert set(seen_encode) == {(1, 3, 8, 8), (1, 3, 16, 4), (1, 3, 4, 16)}


def test_secondary_oom_falls_back_to_primary_only_preserving_clones(monkeypatch):
    d0 = torch.device("cpu:0")
    d1 = torch.device("cpu:1")
    monkeypatch.setattr(comfy.model_management, "is_device_cpu", lambda dev: False)
    monkeypatch.setattr(comfy.model_management, "set_torch_device", lambda dev: None)
    monkeypatch.setattr(comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(comfy.model_management, "get_all_torch_devices", lambda exclude_current=False: [d0, d1])
    monkeypatch.setattr(comfy.model_management, "loaded_models", lambda: [])
    monkeypatch.setattr(comfy.model_management, "supports_dtype", lambda dev, dt: True)
    active_exc_at_retry = []
    monkeypatch.setattr(comfy.model_management, "soft_empty_cache", lambda: active_exc_at_retry.append(sys.exc_info()[1]))
    monkeypatch.setattr(comfy.model_management, "raise_non_oom", lambda e: (_ for _ in ()).throw(e) if "secondary oom" not in str(e) else None)

    loaded_counts = []

    def fail_secondary_load(models, **kwargs):
        loaded_counts.append(len(models))
        if len(models) > 1:
            raise RuntimeError("secondary oom")
        active_exc_at_retry.append(sys.exc_info()[1])

    monkeypatch.setattr(comfy.model_management, "load_models_gpu", fail_secondary_load)

    vae = make_fake_vae(d0, has_init=True)
    mg_vae = nodes_multigpu.MultiGPUVAESplitNode.execute(vae, max_gpus=2).result[0]

    out_batch = mg_vae.decode(torch.randn(2, 4, 8, 8))
    assert out_batch.shape == (2, 16, 16, 3)

    active_exc_at_retry.clear()
    out_tiled = mg_vae.decode_tiled(torch.randn(1, 4, 16, 16), tile_x=8, tile_y=8, overlap=2)
    assert out_tiled.shape == (1, 32, 32, 3)
    assert 1 in loaded_counts
    assert len(active_exc_at_retry) == 3 and all(e is None for e in active_exc_at_retry)
    assert d1 in mg_vae.multigpu_clones
