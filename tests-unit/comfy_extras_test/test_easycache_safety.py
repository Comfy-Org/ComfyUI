import threading

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_prefetch as model_prefetch
from comfy.model_sampling import CONST
from comfy_extras.nodes_easycache import EasyCacheHolder, easycache_forward_wrapper


class _RecordingMallocGraph:
    def __init__(self):
        self._comfy_active = True
        self.paused = False
        self.depth = 0
        self.max_depth = 0
        self.pause_calls = 0
        self.resume_calls = 0

    def pause(self, sync=False):
        self.pause_calls += 1
        self.depth += 1
        self.max_depth = max(self.max_depth, self.depth)
        self.paused = True

    def resume(self, sync=False):
        self.resume_calls += 1
        self.depth -= 1
        assert self.depth >= 0
        self.paused = self.depth > 0


def _make_holder(**kwargs):
    defaults = dict(
        reuse_threshold=10.0,
        start_percent=0.0,
        end_percent=1.0,
        subsample_factor=1,
        offload_cache_diff=False,
        verbose=False,
        output_channels=4,
    )
    defaults.update(kwargs)
    holder = EasyCacheHolder(**defaults)
    holder.start_t = 10.0
    holder.end_t = 0.0
    return holder


def test_easycache_apply_cache_diff_does_not_mutate_caller_x_and_matches_const_denoised():
    holder = _make_holder(output_channels=4)
    model_sampling = CONST()
    sigma = torch.tensor([0.5])

    def fake_diffusion_model(x, transformer_options):
        return x * 0.25 - 1.5

    uuids = ["cond_0"]
    # Step 1 & Step 2: computed steps to initialize cache_diff and relative_transformation_rate
    for val in (2.0, 2.05):
        x_step = torch.full((1, 4, 2, 2), val)
        opts = {"easycache": holder, "sigmas": sigma, "uuids": uuids}
        easycache_forward_wrapper(fake_diffusion_model, x_step, opts)

    assert holder.total_steps_skipped == 0

    # Step 3: skipped step through CONST._apply_model-equivalent path where xc aliases x
    x = torch.full((1, 4, 2, 2), 2.1)
    orig_x = x.clone()
    xc = model_sampling.calculate_input(sigma, x)
    assert xc.data_ptr() == x.data_ptr()

    expected_diff = holder.uuid_cache_diffs["cond_0"].clone()
    opts = {"easycache": holder, "sigmas": sigma, "uuids": uuids}

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Expected EasyCache to skip this step")

    model_output = easycache_forward_wrapper(fail_if_called, xc, opts)
    assert holder.total_steps_skipped == 1
    # Caller input tensor must never be mutated in-place
    assert torch.equal(x, orig_x)

    denoised = model_sampling.calculate_denoised(sigma, model_output.float(), x)
    expected_denoised = model_sampling.calculate_denoised(sigma, (orig_x + expected_diff).float(), orig_x)
    assert torch.max(torch.abs(denoised - expected_denoised)).item() == 0.0


def test_easycache_apply_cache_diff_av_and_mismatched_dims_do_not_mutate_caller():
    holder = _make_holder(output_channels=4)
    holder.first_cond_uuid = "cond_a"
    holder.uuid_cache_diffs["cond_a"] = torch.ones((1, 4, 2, 2))
    holder.uuid_cache_diffs["cond_b"] = torch.full((1, 4, 2, 2), 2.0)
    holder.uuid_cache_diffs_audio["cond_a"] = torch.full((1, 4, 3), 3.0)
    holder.uuid_cache_diffs_audio["cond_b"] = torch.full((1, 4, 3), 4.0)

    video = torch.zeros((2, 4, 2, 2))
    audio = torch.zeros((2, 4, 3))
    video_orig = video.clone()
    audio_orig = audio.clone()

    out_v = holder.apply_cache_diff(video, ["cond_a", "cond_b"])
    out_a = holder.apply_cache_diff(audio, ["cond_a", "cond_b"], is_audio=True)

    assert torch.equal(video, video_orig)
    assert torch.equal(audio, audio_orig)
    assert torch.equal(out_v[:1], torch.ones((1, 4, 2, 2)))
    assert torch.equal(out_v[1:], torch.full((1, 4, 2, 2), 2.0))
    assert torch.equal(out_a[:1], torch.full((1, 4, 3), 3.0))
    assert torch.equal(out_a[1:], torch.full((1, 4, 3), 4.0))

    # Mismatched spatial dims (allow_mismatch=True) also must not mutate caller tensor
    bigger_x = torch.zeros((1, 4, 4, 4))
    bigger_orig = bigger_x.clone()
    out_mismatch = holder.apply_cache_diff(bigger_x, ["cond_a"])
    assert torch.equal(bigger_x, bigger_orig)
    assert torch.equal(out_mismatch[:, :, 2:, 2:], torch.ones((1, 4, 2, 2)))
    assert torch.equal(out_mismatch[:, :, :2, :], torch.zeros((1, 4, 2, 4)))


def test_easycache_pauses_malloc_graph_during_cache_updates_and_skips(monkeypatch):
    graph = _RecordingMallocGraph()
    monkeypatch.setattr(model_prefetch, "MALLOC_GRAPHS", {threading.get_ident(): graph})

    holder = _make_holder(output_channels=4)
    events = []

    orig_update = holder.update_cache_diff
    orig_subsample = holder.subsample
    orig_apply = holder.apply_cache_diff

    def spy_update(*a, **kw):
        events.append(("update_cache_diff", kw.get("is_audio", False), graph.paused))
        return orig_update(*a, **kw)

    def spy_subsample(*a, **kw):
        events.append(("subsample", kw.get("clone", True), graph.paused))
        return orig_subsample(*a, **kw)

    def spy_apply(*a, **kw):
        events.append(("apply_cache_diff", kw.get("is_audio", False), graph.paused))
        return orig_apply(*a, **kw)

    holder.update_cache_diff = spy_update
    holder.subsample = spy_subsample
    holder.apply_cache_diff = spy_apply

    sigma = torch.tensor([0.5])

    def fake_av_model(inputs, transformer_options):
        events.append(("executor", False, graph.paused))
        return [inputs[0] * 0.5 + 0.1, inputs[1] * 0.5 - 0.1]

    # Step 1 & Step 2: computed steps (video + audio)
    for val in (1.0, 1.02):
        av_x = [torch.full((1, 4, 2, 2), val), torch.full((1, 4, 2, 2), val)]
        opts = {"easycache": holder, "sigmas": sigma, "uuids": ["u0"]}
        easycache_forward_wrapper(fake_av_model, av_x, opts)
        assert not graph.paused

    # Step 3: skipped step (first cond marks skip_current_step=True)
    av_x_skip = [torch.full((1, 4, 2, 2), 1.03), torch.full((1, 4, 2, 2), 1.03)]
    orig_v, orig_a = av_x_skip[0].clone(), av_x_skip[1].clone()
    opts_skip = {"easycache": holder, "sigmas": sigma, "uuids": ["u0"]}
    out_skip = easycache_forward_wrapper(fake_av_model, av_x_skip, opts_skip)
    assert not graph.paused
    assert holder.skip_current_step is True
    assert torch.equal(av_x_skip[0], orig_v)
    assert torch.equal(av_x_skip[1], orig_a)
    assert isinstance(out_skip, list) and len(out_skip) == 2

    # Step 3b: secondary cond path (skip_current_step already True)
    holder.uuid_cache_diffs["u1"] = holder.uuid_cache_diffs["u0"].clone()
    holder.uuid_cache_diffs_audio["u1"] = holder.uuid_cache_diffs_audio["u0"].clone()
    av_x_skip2 = [torch.full((1, 4, 2, 2), 1.03), torch.full((1, 4, 2, 2), 1.03)]
    opts_skip2 = {"easycache": holder, "sigmas": sigma, "uuids": ["u1"]}
    easycache_forward_wrapper(fake_av_model, av_x_skip2, opts_skip2)
    assert not graph.paused

    # Step 4: past_end_timestep path must still run executor unpaused
    av_x_end = [torch.full((1, 4, 2, 2), 1.04), torch.full((1, 4, 2, 2), 1.04)]
    opts_end = {"easycache": holder, "sigmas": torch.tensor([0.0]), "uuids": ["u0"]}
    easycache_forward_wrapper(fake_av_model, av_x_end, opts_end)
    assert not graph.paused

    # Executor must ALWAYS run with malloc_graph unpaused
    executor_events = [paused for name, _, paused in events if name == "executor"]
    assert executor_events == [False, False, False]

    # Every EasyCache allocation / cache-diff update / skip application must run with malloc_graph paused
    cache_events = [(name, flag, paused) for name, flag, paused in events if name != "executor"]
    assert any(name == "update_cache_diff" and not flag for name, flag, _ in cache_events)
    assert any(name == "update_cache_diff" and flag for name, flag, _ in cache_events)
    assert any(name == "subsample" for name, _, _ in cache_events)
    assert any(name == "apply_cache_diff" and not flag for name, flag, _ in cache_events)
    assert any(name == "apply_cache_diff" and flag for name, flag, _ in cache_events)
    assert all(paused for _, _, paused in cache_events), f"Unpaused cache events: {cache_events}"

    # Pause/resume must be balanced and non-nested
    assert graph.pause_calls == graph.resume_calls
    assert graph.pause_calls > 0
    assert graph.max_depth == 1
    assert graph.depth == 0


def test_easycache_apply_cache_diff_audio_mismatch_uses_audio_cache_diffs():
    holder = _make_holder(output_channels=4)
    holder.allow_mismatch = False
    # Audio cache exists with shape (1, 4, 5), video cache does NOT have this uuid
    holder.uuid_cache_diffs_audio["audio_only"] = torch.zeros((1, 4, 5))

    ax = torch.zeros((1, 4, 7))
    with pytest.raises(ValueError, match=r"torch\.Size\(\[1, 4, 5\]\).*torch\.Size\(\[1, 4, 7\]\)"):
        holder.apply_cache_diff(ax, ["audio_only"], is_audio=True)

    # Also verify when video cache has a different shape under the same uuid, error reports audio shape
    holder.uuid_cache_diffs["shared_uid"] = torch.zeros((1, 4, 9, 9))
    holder.uuid_cache_diffs_audio["shared_uid"] = torch.zeros((1, 4, 5))
    with pytest.raises(ValueError, match=r"torch\.Size\(\[1, 4, 5\]\).*torch\.Size\(\[1, 4, 7\]\)"):
        holder.apply_cache_diff(ax, ["shared_uid"], is_audio=True)
