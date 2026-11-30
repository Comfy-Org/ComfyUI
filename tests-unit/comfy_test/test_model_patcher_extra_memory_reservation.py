from unittest import mock

import torch
import torch.nn as nn

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

import comfy.model_patcher


def _make_patcher():
    """A minimal CPU-only ModelPatcher wrapping a tiny real nn.Module, same
    construction pattern as test_model_patcher_dynamic_buffer_restore.py."""
    cpu = torch.device("cpu")
    model = nn.Linear(4, 4)  # state_dict: weight (4*4*4=64 bytes fp32) + bias (4*4=16 bytes)
    model.model_loaded_weight_memory = 0
    patcher = comfy.model_patcher.ModelPatcher(model, cpu, cpu)
    return patcher, model


def test_model_size_unaffected_with_no_reservations():
    """Regression guard: a patcher with no third-party reservations reports
    exactly what it always did -- the fix must be a no-op by default."""
    patcher, model = _make_patcher()
    base_size = comfy.model_management.module_size(model)

    assert patcher.model_size() == base_size
    assert patcher.loaded_size() == 0
    assert patcher.extra_memory_reserved() == 0


def test_before_the_fix_a_plugin_reservation_would_be_invisible():
    """Demonstrates the actual bug this fix closes: a plugin (e.g. TrueSight's
    modulation hook) preparing e.g. 10 GiB of artifacts outside self.model's
    state_dict has no seam to declare that, so model_size()/loaded_size() --
    and therefore load_models_gpu's capacity planning -- never see it.
    extra_memory_reservations defaulting to {} is exactly that "before" state:
    nothing is reserved, so reported size matches raw module size regardless
    of how much a plugin actually holds."""
    patcher, model = _make_patcher()
    base_size = comfy.model_management.module_size(model)
    simulated_plugin_artifact_bytes = 10 * 1024 ** 3  # 10 GiB, same order of
    # magnitude as the TrueSight modulation-hook over-commit this investigation
    # documented on a 32GB card.

    # The plugin never calls the new API -- this is "before": the undercount.
    assert patcher.model_size() == base_size
    assert base_size < simulated_plugin_artifact_bytes


def test_after_the_fix_add_extra_memory_reservation_is_counted():
    """The 'after': a plugin declares its off-module artifact, and both
    model_size() (used for the overall capacity check) and loaded_size()
    (used for the loaded/offloaded split) reflect it immediately."""
    patcher, model = _make_patcher()
    base_size = comfy.model_management.module_size(model)
    reservation = 10 * 1024 ** 3

    patcher.add_extra_memory_reservation("truesight_modulation_artifact", reservation)

    assert patcher.extra_memory_reserved() == reservation
    assert patcher.model_size() == base_size + reservation
    assert patcher.loaded_size() == reservation  # model_loaded_weight_memory is 0 here


def test_model_memory_required_reflects_the_reservation():
    """The actual code path load_models_gpu's capacity check calls through --
    LoadedModel.model_memory()/model_memory_required() -- must also reflect
    the reservation, not just the lower-level ModelPatcher methods."""
    patcher, model = _make_patcher()
    base_size = comfy.model_management.module_size(model)
    reservation = 10 * 1024 ** 3
    patcher.add_extra_memory_reservation("prepared_artifact", reservation)

    loaded_model = comfy.model_management.LoadedModel(patcher)

    # model_memory() is model_size() -- always includes the reservation.
    assert loaded_model.model_memory() == base_size + reservation

    # model_memory_required() branches on whether `device` is the model's
    # current_loaded_device() (== self.model.device, which __init__ defaults
    # to offload_device -- cpu in this test, same as load_device):
    #   - same device as currently loaded -> "how much MORE to fully load" ==
    #     model_offloaded_memory() == model_size() - loaded_size(). Since the
    #     reservation is already-resident (not something load_models_gpu
    #     needs to newly allocate), it correctly cancels out of this delta:
    #     (base+reservation) - (0+reservation) == base.
    assert loaded_model.model_memory_required(patcher.load_device) == base_size

    # - a DIFFERENT device than currently loaded -> "how much to load it
    #   there from scratch" == the full model_memory(), reservation included.
    #   This is the actual bug this fix closes: before it, a plugin's
    #   off-module artifact was invisible here too, so load_models_gpu would
    #   under-reserve capacity when placing the model on a new device.
    other_device = torch.device("meta")
    assert loaded_model.model_memory_required(other_device) == base_size + reservation


def test_remove_extra_memory_reservation_restores_baseline():
    patcher, model = _make_patcher()
    base_size = comfy.model_management.module_size(model)
    patcher.add_extra_memory_reservation("temp_artifact", 5 * 1024 ** 2)
    assert patcher.model_size() == base_size + 5 * 1024 ** 2

    patcher.remove_extra_memory_reservation("temp_artifact")

    assert patcher.extra_memory_reserved() == 0
    assert patcher.model_size() == base_size


def test_remove_extra_memory_reservation_is_idempotent_for_unknown_key():
    patcher, _ = _make_patcher()
    patcher.remove_extra_memory_reservation("never_registered")  # must not raise


def test_add_extra_memory_reservation_rejects_negative_bytes():
    patcher, _ = _make_patcher()
    try:
        patcher.add_extra_memory_reservation("bad", -1)
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_multiple_reservations_from_different_keys_sum():
    """Two independent patches/hooks on the same model each declare their own
    artifact; both must be counted, keyed independently so one doesn't clobber
    the other (e.g. TrueSight's modulation hook and a separate linears hook)."""
    patcher, model = _make_patcher()
    base_size = comfy.model_management.module_size(model)

    patcher.add_extra_memory_reservation("modulation_artifact", 3 * 1024 ** 3)
    patcher.add_extra_memory_reservation("linears_artifact", 2 * 1024 ** 3)

    assert patcher.extra_memory_reserved() == 5 * 1024 ** 3
    assert patcher.model_size() == base_size + 5 * 1024 ** 3

    patcher.remove_extra_memory_reservation("modulation_artifact")
    assert patcher.extra_memory_reserved() == 2 * 1024 ** 3


def test_reservation_survives_clone():
    """clone() must carry reservations forward, same convention as
    object_patches -- otherwise every clone() call in ComfyUI's own code
    (which happens constantly, e.g. per-sampler-call hook application) would
    silently drop a plugin's declared memory and reintroduce the bug."""
    patcher, model = _make_patcher()
    patcher.add_extra_memory_reservation("artifact", 1024 ** 3)

    cloned = patcher.clone()

    assert cloned.extra_memory_reserved() == 1024 ** 3
    # And it's a real copy, not a shared reference -- mutating the clone must
    # not affect the original.
    cloned.add_extra_memory_reservation("artifact", 2 * 1024 ** 3)
    assert patcher.extra_memory_reserved() == 1024 ** 3
    assert cloned.extra_memory_reserved() == 2 * 1024 ** 3


def test_model_patcher_dynamic_loaded_size_includes_reservation(monkeypatch):
    """ModelPatcherDynamic overrides loaded_size() separately (it adds the
    aimdo vbar's own loaded_size()) -- confirm the fix covers that override
    too, not just the base ModelPatcher class."""
    monkeypatch.setattr(comfy.model_patcher.comfy_aimdo.host_buffer, "HostBuffer", mock.MagicMock())
    cpu = torch.device("cpu")
    model = nn.Linear(4, 4)
    model.model_loaded_weight_memory = 0

    patcher = object.__new__(comfy.model_patcher.ModelPatcherDynamic)
    comfy.model_patcher.ModelPatcher.__init__(patcher, model, cpu, cpu)
    comfy.model_patcher.ModelPatcherDynamic.__init__(patcher, model, cpu, cpu)

    reservation = 7 * 1024 ** 3
    patcher.add_extra_memory_reservation("artifact", reservation)

    # No vbar created yet (_vbar_get() returns None before load()), so
    # loaded_size() should be exactly model_loaded_weight_memory + reservation.
    assert patcher.loaded_size() == reservation
