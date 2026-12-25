from unittest.mock import Mock

import numpy as np
import torch

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy_extras.nodes_mesh_postprocess as mesh_post  # noqa: E402


def _make_quad_mesh(uv_min=0.1, uv_max=0.9):
    verts = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int64)
    uv = np.array(
        [
            [uv_min, uv_min],
            [uv_max, uv_min],
            [uv_max, uv_max],
            [uv_min, uv_max],
        ],
        dtype=np.float32,
    )
    normals = torch.tensor([[0.0, 0.0, 1.0]] * 4, dtype=torch.float32)
    return verts, faces, uv, normals


def test_bake_ambient_occlusion_runs_without_grad_and_calls_soft_empty_cache(monkeypatch):
    verts, faces, uv, normals = _make_quad_mesh()
    grad_states = []
    real_any_hit = mesh_post._any_hit_rays_bvh

    def spy_any_hit(*args, **kwargs):
        grad_states.append(torch.is_grad_enabled())
        return real_any_hit(*args, **kwargs)

    soft_empty_mock = Mock()
    monkeypatch.setattr(mesh_post, "_any_hit_rays_bvh", spy_any_hit)
    monkeypatch.setattr(mesh_post.comfy.model_management, "soft_empty_cache", soft_empty_mock)

    out = mesh_post._bake_ambient_occlusion(
        verts,
        faces,
        verts.numpy(),
        faces.numpy().astype(np.uint32),
        uv,
        normals,
        resolution=32,
        num_samples=4,
    )

    assert grad_states and all(state is False for state in grad_states)
    assert out.shape == (32, 32, 3)
    assert np.all(np.isfinite(out))
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
    assert soft_empty_mock.call_count >= 1


def test_ao_ray_chunk_size_caps_on_mps_without_ck(monkeypatch):
    monkeypatch.setattr(mesh_post.comfy.model_management, "get_free_memory", lambda _dev: 36 * (1024**3))

    mps_dev = Mock()
    mps_dev.type = "mps"
    cpu_dev = torch.device("cpu")

    mps_chunk = mesh_post._ao_ray_chunk_size(mps_dev, bvh={}, num_samples=64)
    cpu_chunk = mesh_post._ao_ray_chunk_size(cpu_dev, bvh={}, num_samples=64)

    assert mps_chunk <= 1 << 18
    assert mps_chunk >= 1 << 16
    assert cpu_chunk == 1 << 22


def test_flush_mps_cache_synchronizes_only_on_mps(monkeypatch):
    soft_empty_mock = Mock()
    mps_mock = Mock()
    monkeypatch.setattr(mesh_post.comfy.model_management, "soft_empty_cache", soft_empty_mock)
    monkeypatch.setattr(mesh_post.torch, "mps", mps_mock, raising=False)

    mps_dev = Mock()
    mps_dev.type = "mps"
    mesh_post._flush_mps_cache(mps_dev)
    mps_mock.synchronize.assert_called_once_with()
    assert soft_empty_mock.call_count == 1

    mesh_post._flush_mps_cache(torch.device("cpu"))
    mps_mock.synchronize.assert_called_once()
    assert soft_empty_mock.call_count == 2


def test_bake_ambient_occlusion_mps_chunking_matches_unchunked_output(monkeypatch):
    # uv [0.05, 0.95] at 320x320 covers ~82,944 texels (> 65,536 bp_chunk) to exercise both
    # closest-point chunking and MPS ray chunking.
    verts, faces, uv, normals = _make_quad_mesh(uv_min=0.05, uv_max=0.95)
    monkeypatch.setattr(mesh_post.comfy.model_management, "get_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(mesh_post.comfy.model_management, "get_free_memory", lambda _dev: 36 * (1024**3))

    torch.manual_seed(0)
    monkeypatch.setattr(mesh_post, "_use_mps_chunked_bvh", lambda _dev, _bvh: False)
    expected = mesh_post._bake_ambient_occlusion(
        verts,
        faces,
        verts.numpy(),
        faces.numpy().astype(np.uint32),
        uv,
        normals,
        resolution=320,
        num_samples=4,
    )

    closest_sizes = []
    ray_sizes = []
    real_closest = mesh_post._closest_points_on_mesh_bvh
    real_any_hit = mesh_post._any_hit_rays_bvh
    soft_empty_mock = Mock()

    def spy_closest(Q, tri, bvh, *args, **kwargs):
        closest_sizes.append(int(Q.shape[0]))
        return real_closest(Q, tri, bvh, *args, **kwargs)

    def spy_any_hit(oo, d, tri, bvh, *args, **kwargs):
        ray_sizes.append(int(oo.shape[0]))
        return real_any_hit(oo, d, tri, bvh, *args, **kwargs)

    monkeypatch.setattr(mesh_post, "_use_mps_chunked_bvh", lambda _dev, _bvh: True)
    monkeypatch.setattr(mesh_post, "_closest_points_on_mesh_bvh", spy_closest)
    monkeypatch.setattr(mesh_post, "_any_hit_rays_bvh", spy_any_hit)
    monkeypatch.setattr(mesh_post.comfy.model_management, "soft_empty_cache", soft_empty_mock)

    torch.manual_seed(0)
    actual = mesh_post._bake_ambient_occlusion(
        verts,
        faces,
        verts.numpy(),
        faces.numpy().astype(np.uint32),
        uv,
        normals,
        resolution=320,
        num_samples=4,
    )

    assert len(closest_sizes) >= 2
    assert max(closest_sizes) <= 1 << 16
    assert len(ray_sizes) >= 2
    assert max(ray_sizes) <= 1 << 18
    assert soft_empty_mock.call_count >= len(closest_sizes) + len(ray_sizes)
    assert np.allclose(actual, expected, atol=1e-6)
