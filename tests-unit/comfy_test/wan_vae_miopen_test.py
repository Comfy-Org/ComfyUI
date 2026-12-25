from types import SimpleNamespace
import pytest
import torch

from comfy.cli_args import args
args.cpu = True

import comfy.model_management as model_management
import comfy.ldm.wan.vae as wan_vae
import comfy.ldm.wan.vae2_2 as wan_vae2_2


class _RecordingEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cudnn_states = []

    def forward(self, x, *args, **kwargs):
        self.cudnn_states.append(torch.backends.cudnn.enabled)
        return torch.zeros((x.shape[0], 4, x.shape[2], x.shape[3], x.shape[4]), dtype=x.dtype, device=x.device)


class _RecordingDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cudnn_states = []

    def forward(self, x, *args, **kwargs):
        self.cudnn_states.append(torch.backends.cudnn.enabled)
        return x


def _make_stub_wan21_vae():
    vae = wan_vae.WanVAE.__new__(wan_vae.WanVAE)
    torch.nn.Module.__init__(vae)
    vae.encoder = _RecordingEncoder()
    vae.conv1 = lambda x: x
    vae.conv2 = lambda x: x
    vae.decoder = _RecordingDecoder()
    return vae


def _make_stub_wan22_vae():
    vae = wan_vae2_2.WanVAE.__new__(wan_vae2_2.WanVAE)
    torch.nn.Module.__init__(vae)
    vae.patch_size = 1
    vae.encoder = _RecordingEncoder()
    vae.conv1 = lambda x: x
    vae.conv2 = lambda x: x
    vae.decoder = _RecordingDecoder()
    return vae


def test_should_disable_miopen_3d_arch_and_env(monkeypatch):
    monkeypatch.delenv(model_management.AMD_ENABLE_MIOPEN_ENV, raising=False)

    monkeypatch.setattr(model_management, "is_amd", lambda: False)
    assert model_management.should_disable_miopen_3d(torch.device("cuda:0")) is False

    monkeypatch.setattr(model_management, "is_amd", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(gcnArchName="gfx1031:sramecc-:xnack-"),
    )
    assert model_management.should_disable_miopen_3d(torch.device("cuda:0")) is True
    assert model_management.should_disable_miopen_3d(torch.device("cpu")) is False

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(gcnArchName="gfx1100"),
    )
    assert model_management.should_disable_miopen_3d(torch.device("cuda:0")) is False

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(gcnArchName="gfx1030"),
    )
    monkeypatch.setenv(model_management.AMD_ENABLE_MIOPEN_ENV, "1")
    assert model_management.should_disable_miopen_3d(torch.device("cuda:0")) is False


@pytest.mark.parametrize("disable_flag,expected_states", [(True, [False, False, False]), (False, [True, True, True])])
def test_wan21_vae_encode_5d_toggles_cudnn_based_on_helper(monkeypatch, disable_flag, expected_states):
    vae = _make_stub_wan21_vae()
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    monkeypatch.setattr(model_management, "should_disable_miopen_3d", lambda _dev: disable_flag)

    x = torch.zeros((1, 3, 5, 4, 4))
    out = vae.encode(x)
    assert out.shape == (1, 2, 5, 4, 4)
    assert vae.encoder.cudnn_states == expected_states
    assert torch.backends.cudnn.enabled is True


def test_wan22_vae_encode_5d_vs_4d_and_decode(monkeypatch):
    vae = _make_stub_wan22_vae()
    monkeypatch.setattr(torch.backends.cudnn, "enabled", True)
    monkeypatch.setattr(model_management, "should_disable_miopen_3d", lambda _dev: True)

    out_5d = vae.encode(torch.zeros((1, 3, 5, 4, 4)))
    assert out_5d.shape == (1, 2, 5, 4, 4)
    assert vae.encoder.cudnn_states == [False, False]

    vae.encoder.cudnn_states.clear()
    out_4d = vae.encode(torch.zeros((1, 3, 4, 4)))
    assert out_4d.shape == (1, 2, 4, 4)
    assert vae.encoder.cudnn_states == [True]

    vae.decode(torch.zeros((1, 2, 2, 4, 4)))
    assert vae.decoder.cudnn_states == [True, True]
    assert torch.backends.cudnn.enabled is True
