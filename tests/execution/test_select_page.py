import pytest

from comfy_execution import jobs


def _entry(key, t, status, event):
    return {
        "prompt": (1, key, {}, {"create_time": t}, []),
        "status": {"status_str": status, "messages": [(event, {"timestamp": t})]},
        "outputs": {"2": {"text": [key]}},
    }


def test_creation_page_skips_unneeded_messages():
    class OffPage(dict):
        def get(self, key, default=None):
            if key == "messages":
                raise AssertionError("Unneeded off-page messages read")
            return super().get(key, default)

    older = _entry("old", 1, "error", "execution_interrupted")
    older["status"] = OffPage(older["status"])
    newer = _entry("new", 2, "error", "execution_error")
    page, total = jobs.get_all_jobs([], [], {"old": older, "new": newer},
                                   status_filter=["failed", "cancelled"], limit=1)
    assert total == 2
    assert page == [jobs.normalize_history_item("new", newer)]


@pytest.mark.parametrize("mask", range(8))
@pytest.mark.parametrize("order", ["asc", "desc"])
def test_filtered_page_matches_full_slice(mask, order):
    statuses = ["completed", "failed", "cancelled"]
    history = {
        "a": _entry("a", 1, "error", "execution_interrupted"),
        "b": _entry("b", 1, "success", "execution_success"),
        "c": _entry("c", 2, "error", "execution_error"),
        "d": _entry("d", None, "success", "execution_success"),
    }
    running = [(0, "a", {}, {"create_time": 1}, [])]
    requested = ["in_progress"] + [s for i, s in enumerate(statuses) if mask & (1 << i)]
    kwargs = dict(status_filter=requested, sort_order=order)
    full, total = jobs.get_all_jobs(running, [], history, **kwargs)
    for offset in range(6):
        assert jobs.get_all_jobs(running, [], history, limit=2, offset=offset, **kwargs) == (
            full[offset:offset + 2], total
        )


def test_off_page_outputs_are_not_summarized(monkeypatch):
    older = _entry("old", 1, "error", "execution_error")
    newer = _entry("new", 2, "error", "execution_interrupted")
    expected = jobs.normalize_history_item("new", newer)
    summarize = jobs.get_outputs_summary

    def checked(outputs):
        assert outputs is newer["outputs"]
        return summarize(outputs)

    monkeypatch.setattr(jobs, "get_outputs_summary", checked)
    assert jobs.get_all_jobs([], [], {"old": older, "new": newer}, limit=1) == ([expected], 2)
