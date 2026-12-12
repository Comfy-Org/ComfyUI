import torch
import torch.nn as nn

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.lora  # noqa: E402
import comfy.model_management  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.patcher_extension import PatcherInjection  # noqa: E402


class _TinyDiffusionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)


class _TinyBaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = _TinyDiffusionModel()


class _TinyClipStage(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)


class _TinyClip:
    def __init__(self, cond_stage_model: nn.Module, patcher: comfy.model_patcher.ModelPatcher):
        self.cond_stage_model = cond_stage_model
        self.patcher = patcher

    def clone(self):
        return _TinyClip(self.cond_stage_model, self.patcher.clone())

    def add_patches(self, patches, strength_patch=1.0, strength_model=1.0):
        return self.patcher.add_patches(patches, strength_patch, strength_model)


def _make_lora_sd(prefix: str, seed: int, rank: int = 4, alpha: float = 4.0):
    g = torch.Generator().manual_seed(seed)
    down = torch.randn((rank, 16), generator=g, dtype=torch.float32) * 0.25
    up = torch.randn((16, rank), generator=g, dtype=torch.float32) * 0.25
    return {
        f"{prefix}.lora_down.weight": down,
        f"{prefix}.lora_up.weight": up,
        f"{prefix}.alpha": torch.tensor(alpha, dtype=torch.float32),
    }, down, up, alpha


def test_model_patcher_eject_model_unwinds_in_lifo_order():
    model = _TinyBaseModel()
    cpu = torch.device("cpu")
    patcher = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    events = []

    def _inj(label):
        return PatcherInjection(
            inject=lambda _p: events.append(f"in:{label}"),
            eject=lambda _p: events.append(f"out:{label}"),
        )

    patcher.set_injections("group_a", [_inj("a1"), _inj("a2")])
    patcher.set_injections("group_b", [_inj("b1"), _inj("b2")])

    patcher.inject_model()
    assert events == ["in:a1", "in:a2", "in:b1", "in:b2"]

    events.clear()
    patcher.eject_model()
    assert events == ["out:b2", "out:b1", "out:a2", "out:a1"]


def test_stacked_bypass_lora_model_preserves_all_loras_and_ejects_cleanly(monkeypatch):
    torch.manual_seed(0)
    cpu = torch.device("cpu")
    model = _TinyBaseModel()
    base_patcher = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(
        comfy.lora,
        "model_lora_keys_unet",
        lambda _m, key_map=None: {**(key_map or {}), "lora_unet_proj": "diffusion_model.proj.weight"},
    )

    lora1_sd, d1, u1, a1 = _make_lora_sd("lora_unet_proj", seed=11)
    lora2_sd, d2, u2, a2 = _make_lora_sd("lora_unet_proj", seed=22)

    s1, s2 = 0.7, 0.5
    p1, _ = comfy.sd.load_bypass_lora_for_models(base_patcher, None, lora1_sd, s1, 0.0)
    p2, _ = comfy.sd.load_bypass_lora_for_models(p1, None, lora2_sd, s2, 0.0)

    x = torch.randn(3, 16)
    base_out = model.diffusion_model.proj(x).clone()
    delta1 = ((x @ d1.T) @ u1.T) * (a1 / d1.shape[0]) * s1
    delta2 = ((x @ d2.T) @ u2.T) * (a2 / d2.shape[0]) * s2

    # Stacked patcher applies both LoRAs, not only the second.
    p2.inject_model()
    stacked_out = model.diffusion_model.proj(x).clone()
    torch.testing.assert_close(stacked_out, base_out + delta1 + delta2, rtol=1e-5, atol=1e-5)

    # Ejection unwinds in LIFO order and restores the original forward without leaving a dead hook.
    p2.eject_model()
    restored_out = model.diffusion_model.proj(x).clone()
    torch.testing.assert_close(restored_out, base_out, rtol=0, atol=0)
    assert getattr(model.diffusion_model.proj, "comfy_force_forward", False) is False

    # Re-injection after clean ejection remains deterministic and repeatable.
    p2.inject_model()
    reinjected_out = model.diffusion_model.proj(x).clone()
    torch.testing.assert_close(reinjected_out, base_out + delta1 + delta2, rtol=1e-5, atol=1e-5)
    p2.eject_model()

    # Original single-LoRA clone must not have been mutated by stacking onto p2.
    p1.inject_model()
    single_out = model.diffusion_model.proj(x).clone()
    torch.testing.assert_close(single_out, base_out + delta1, rtol=1e-5, atol=1e-5)
    p1.eject_model()


def test_stacked_bypass_lora_clip_preserves_all_loras_and_ejects_cleanly(monkeypatch):
    torch.manual_seed(1)
    cpu = torch.device("cpu")
    stage = _TinyClipStage()
    clip = _TinyClip(stage, comfy.model_patcher.ModelPatcher(stage, load_device=cpu, offload_device=cpu))

    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: cpu)
    monkeypatch.setattr(
        comfy.lora,
        "model_lora_keys_clip",
        lambda _m, key_map=None: {**(key_map or {}), "lora_te_proj": "proj.weight"},
    )

    lora1_sd, d1, u1, a1 = _make_lora_sd("lora_te_proj", seed=33)
    lora2_sd, d2, u2, a2 = _make_lora_sd("lora_te_proj", seed=44)

    s1, s2 = 0.6, 0.4
    _, c1 = comfy.sd.load_bypass_lora_for_models(None, clip, lora1_sd, 0.0, s1)
    _, c2 = comfy.sd.load_bypass_lora_for_models(None, c1, lora2_sd, 0.0, s2)

    x = torch.randn(2, 16)
    base_out = stage.proj(x).clone()
    delta1 = ((x @ d1.T) @ u1.T) * (a1 / d1.shape[0]) * s1
    delta2 = ((x @ d2.T) @ u2.T) * (a2 / d2.shape[0]) * s2

    c2.patcher.inject_model()
    stacked_out = stage.proj(x).clone()
    torch.testing.assert_close(stacked_out, base_out + delta1 + delta2, rtol=1e-5, atol=1e-5)

    c2.patcher.eject_model()
    restored_out = stage.proj(x).clone()
    torch.testing.assert_close(restored_out, base_out, rtol=0, atol=0)
    assert getattr(stage.proj, "comfy_force_forward", False) is False


def test_releasing_uninjected_stacked_clone_does_not_eject_active_source(monkeypatch):
    torch.manual_seed(2)
    cpu = torch.device("cpu")
    monkeypatch.setattr(comfy.model_management, "get_torch_device", lambda: cpu)

    model = _TinyBaseModel()
    base_patcher = comfy.model_patcher.ModelPatcher(model, load_device=cpu, offload_device=cpu)
    monkeypatch.setattr(
        comfy.lora,
        "model_lora_keys_unet",
        lambda _m, key_map=None: {**(key_map or {}), "lora_unet_proj": "diffusion_model.proj.weight"},
    )

    lora1_sd, d1, u1, a1 = _make_lora_sd("lora_unet_proj", seed=55)
    lora2_sd, d2, u2, a2 = _make_lora_sd("lora_unet_proj", seed=66)
    s1, s2 = 0.8, 0.5
    x = torch.randn(2, 16)
    base_out = model.diffusion_model.proj(x).clone()
    delta1 = ((x @ d1.T) @ u1.T) * (a1 / d1.shape[0]) * s1
    delta2 = ((x @ d2.T) @ u2.T) * (a2 / d2.shape[0]) * s2

    p1, _ = comfy.sd.load_bypass_lora_for_models(base_patcher, None, lora1_sd, s1, 0.0)
    p1.inject_model()
    assert p1.is_injected is True

    # Stacking onto an active source creates an uninjected clone; releasing it must not deactivate p1.
    p2, _ = comfy.sd.load_bypass_lora_for_models(p1, None, lora2_sd, s2, 0.0)
    assert p2.is_injected is False
    p2.detach(unpatch_all=False)
    assert p1.is_injected is True
    torch.testing.assert_close(model.diffusion_model.proj(x), base_out + delta1, rtol=1e-5, atol=1e-5)

    # Once p1 is ejected, injecting p2 applies both LoRAs rather than short-circuiting on stale is_injected.
    p1.eject_model()
    p2.inject_model()
    torch.testing.assert_close(model.diffusion_model.proj(x), base_out + delta1 + delta2, rtol=1e-5, atol=1e-5)
    p2.eject_model()
    torch.testing.assert_close(model.diffusion_model.proj(x), base_out, rtol=0, atol=0)

    # Same lifecycle guarantee for stacked CLIP bypass LoRAs.
    stage = _TinyClipStage()
    clip = _TinyClip(stage, comfy.model_patcher.ModelPatcher(stage, load_device=cpu, offload_device=cpu))
    monkeypatch.setattr(
        comfy.lora,
        "model_lora_keys_clip",
        lambda _m, key_map=None: {**(key_map or {}), "lora_te_proj": "proj.weight"},
    )
    clora1_sd, cd1, cu1, ca1 = _make_lora_sd("lora_te_proj", seed=77)
    clora2_sd, cd2, cu2, ca2 = _make_lora_sd("lora_te_proj", seed=88)
    cbase = stage.proj(x).clone()
    cdelta1 = ((x @ cd1.T) @ cu1.T) * (ca1 / cd1.shape[0]) * s1
    cdelta2 = ((x @ cd2.T) @ cu2.T) * (ca2 / cd2.shape[0]) * s2

    _, c1 = comfy.sd.load_bypass_lora_for_models(None, clip, clora1_sd, 0.0, s1)
    c1.patcher.inject_model()
    _, c2 = comfy.sd.load_bypass_lora_for_models(None, c1, clora2_sd, 0.0, s2)
    assert c2.patcher.is_injected is False
    c2.patcher.detach(unpatch_all=False)
    assert c1.patcher.is_injected is True
    torch.testing.assert_close(stage.proj(x), cbase + cdelta1, rtol=1e-5, atol=1e-5)

    c1.patcher.eject_model()
    c2.patcher.inject_model()
    torch.testing.assert_close(stage.proj(x), cbase + cdelta1 + cdelta2, rtol=1e-5, atol=1e-5)
    c2.patcher.eject_model()
    torch.testing.assert_close(stage.proj(x), cbase, rtol=0, atol=0)
