"""Contract test for app/agent_host.py against a fake v1 host."""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
import os
import threading
import time
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import folder_paths
from app import agent_host
from comfy.cli_args import DEFAULT_VERSION_STRING
from comfy_api import feature_flags


class FakeHost:
    def __init__(self):
        self.state = {"state": "starting", "url": None, "reason": None, "restarts": 0, "max_restarts": 3}
        self.started = None
        self.on_change = None
        self.stopped = 0
        self.registered = []

    def start(self, *, comfy_url, comfy_path, logger, on_change=None):
        self.started = {"comfy_url": comfy_url, "comfy_path": comfy_path, "logger": logger}
        self.on_change = on_change

    def stop(self, timeout=10.0):
        self.stopped += 1

    def status(self):
        return dict(self.state)

    def register(self, app):
        # The real host mounts its /api/agent + /api/workflows subapps here; the
        # proxy + trust boundary live in the wheel, so core only hands over app.
        self.registered.append(app)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(agent_host, "_host", None)
    monkeypatch.setattr(agent_host, "_failure", None)
    monkeypatch.setattr(agent_host, "_status_logged", False)
    monkeypatch.setattr(agent_host, "_frontend_outdated", False)
    monkeypatch.setattr(agent_host, "_dispatching", False)
    monkeypatch.setattr(agent_host, "_install_progress", None)
    monkeypatch.setattr(agent_host, "_start_args", None)
    monkeypatch.setattr(agent_host, "_frontend_args", None)
    monkeypatch.setattr(agent_host, "_stopped", False)
    monkeypatch.setattr(agent_host, "_stop_gave_up", False)
    # The loader publishes the agent flag by mutating this shared dict; keep that
    # leakage out of other tests.
    feature_flags.SERVER_FEATURE_FLAGS.pop("agent", None)
    yield
    feature_flags.SERVER_FEATURE_FLAGS.pop("agent", None)


def _entry_points(monkeypatch, eps: dict):
    points = [SimpleNamespace(name=name, load=lambda f=factory: f) for name, factory in eps.items()]
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: points if group == "comfyui.agent" else [])


def _raise(*args, **kwargs):
    raise RuntimeError("broken install")


def _exit(*args, **kwargs):
    raise SystemExit("wrong-architecture wheel")


async def _until(predicate):
    while not predicate():
        await asyncio.sleep(0.02)


def _agent_records(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("[agent-event]")]


def _comfy_path():
    return os.path.dirname(os.path.abspath(folder_paths.__file__))


@pytest.mark.parametrize(
    "eps, loaded, record",
    [
        ({"v1": FakeHost}, True, None),
        ({}, False, "[agent-event] package_missing"),
        ({"v9": FakeHost}, False, "[agent-event] agent_error reason=outdated"),
        ({"v1": _raise}, False, "[agent-event] agent_error reason=unknown"),
        ({"v1": _exit}, False, "[agent-event] agent_error reason=unknown"),
    ],
)
def test_load_finds_v1_or_reports_why_not(monkeypatch, caplog, eps, loaded, record):
    _entry_points(monkeypatch, eps)
    with caplog.at_level(logging.INFO):
        assert agent_host.load() is loaded
    assert _agent_records(caplog) == ([record] if record else [])


def test_broken_entry_point_metadata_does_not_stop_comfyui(monkeypatch, caplog):
    monkeypatch.setattr(importlib.metadata, "entry_points", _raise)
    with caplog.at_level(logging.INFO):
        assert agent_host.load() is False
    assert _agent_records(caplog) == ["[agent-event] agent_error reason=unknown"]


def test_status_reaches_the_flag_and_the_websocket(monkeypatch):
    _entry_points(monkeypatch, {"v1": FakeHost})
    assert agent_host.feature_flag() is None
    agent_host.load()
    sent = []
    agent_host.start(SimpleNamespace(loop=None, send_sync=lambda event, data: sent.append((event, data))), "http", "0.0.0.0", 8188)
    # Records must leave through ComfyUI's own logger; the host is told where
    # ComfyUI lives and the loopback URL to reach it on.
    assert agent_host._host.started == {"comfy_url": "http://127.0.0.1:8188", "comfy_path": _comfy_path(), "logger": logging.getLogger()}
    assert agent_host.feature_flag() == {"state": "starting"}
    agent_host._host.state = {"state": "ready", "url": None, "reason": None}
    agent_host._host.on_change()
    assert sent == [("agent_status", {"state": "ready"})]
    assert feature_flags.get_server_features()["agent"] == sent[0][1]


@pytest.mark.parametrize("url", ["http://127.0.0.1:5555", "/agent", None])
@pytest.mark.parametrize("state", ["starting", "ready"])
def test_the_flag_never_publishes_a_url(monkeypatch, url, state):
    # The proxy is mandatory: the frontend always reaches the agent at /api/agent.
    monkeypatch.setattr(agent_host, "_host", FakeHost())
    agent_host._host.state = {"state": state, "url": url, "reason": None}
    assert agent_host.feature_flag() == {"state": state}


def test_the_flag_carries_a_reason_only_when_set(monkeypatch):
    monkeypatch.setattr(agent_host, "_host", FakeHost())
    agent_host._host.state = {"state": "starting", "url": None, "reason": "crashed"}
    assert agent_host.feature_flag() == {"state": "starting", "reason": "crashed"}
    agent_host._host.state = {"state": "ready", "url": None, "reason": ""}
    assert agent_host.feature_flag() == {"state": "ready"}


@pytest.mark.parametrize(("eps", "reason"), [({}, "package_missing"), ({"v9": FakeHost}, "outdated"), ({"v1": _raise}, "unknown")])
def test_a_package_that_does_not_load_publishes_failed(monkeypatch, eps, reason):
    _entry_points(monkeypatch, eps)
    agent_host.load()
    assert feature_flags.get_server_features()["agent"] == {"state": "failed", "reason": reason}


def test_status_changes_the_flag_does_not_carry_send_nothing(monkeypatch):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    sent = []
    agent_host.start(SimpleNamespace(loop=None, send_sync=lambda event, data: sent.append(data)), "http", "127.0.0.1", 8188)
    agent_host._host.on_change()
    agent_host._host.state = {**agent_host._host.state, "restarts": 1}
    agent_host._host.on_change()  # only the restart count moved
    assert sent == [{"state": "starting"}]


def test_a_raising_status_is_logged_once(monkeypatch, caplog):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    monkeypatch.setattr(agent_host._host, "status", _raise)
    for _ in range(3):
        assert agent_host.feature_flag()["state"] == "failed"
    assert sum("status could not be read" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.parametrize("error", [SystemExit])
def test_any_exception_from_the_package_fails_the_agent_not_comfyui(monkeypatch, error):
    def create():
        raise error()

    _entry_points(monkeypatch, {"v1": create})
    assert agent_host.load() is False


def test_a_status_that_exits_during_load_fails_the_agent_not_comfyui(monkeypatch):
    class ExitingHost(FakeHost):
        status = _exit

    _entry_points(monkeypatch, {"v1": ExitingHost})
    assert agent_host.load() is False
    assert feature_flags.get_server_features()["agent"] == {"state": "failed", "reason": "unknown"}
    agent_host.register(web.Application())
    agent_host.start(SimpleNamespace(loop=None, send_sync=lambda *a: None), "http", "127.0.0.1", 8188)
    assert agent_host._host.registered == [] and agent_host._host.started is None, "a host that exits is disabled"


def test_a_factory_that_returns_no_host_fails_the_agent(monkeypatch):
    _entry_points(monkeypatch, {"v1": object})
    assert agent_host.load() is False
    assert agent_host.feature_flag() == {"state": "failed", "reason": "unknown"}


def test_a_start_that_exits_fails_the_agent_not_comfyui(monkeypatch):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()

    def start(**kwargs):
        raise SystemExit(3)  # what a corrupt or wrong-architecture wheel does

    monkeypatch.setattr(agent_host._host, "start", start)
    sent = []
    agent_host.start(SimpleNamespace(loop=None, send_sync=lambda event, data: sent.append(data)), "http", "127.0.0.1", 8188)
    assert sent == [{"state": "failed", "reason": "spawn_failed"}]


@pytest.mark.parametrize(("address", "url"), [("0.0.0.0", "http://127.0.0.1:8188"), ("", "http://127.0.0.1:8188"), ("::", "http://[::1]:8188"), ("::1", "http://[::1]:8188"), ("192.168.1.5", "http://192.168.1.5:8188")])
def test_comfyui_tells_the_agent_a_url_it_can_reach(monkeypatch, address, url):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    agent_host.start(SimpleNamespace(loop=None, send_sync=lambda event, data: None), "http", address, 8188)
    assert agent_host._host.started["comfy_url"] == url


def test_a_host_that_fails_to_start_reports_failed(monkeypatch, caplog):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    monkeypatch.setattr(agent_host._host, "start", _raise)
    sent = []
    with caplog.at_level(logging.INFO):
        agent_host.start(SimpleNamespace(loop=None, send_sync=lambda event, data: sent.append((event, data))), "http", "127.0.0.1", 8188)
    failed = {"state": "failed", "reason": "spawn_failed"}
    assert agent_host.feature_flag() == failed
    assert sent == [("agent_status", failed)]
    assert _agent_records(caplog) == ["[agent-event] agent_error reason=spawn_failed"]


def test_register_hands_the_host_comfyuis_app(monkeypatch):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    app = object()
    agent_host.register(app)
    assert agent_host._host.registered == [app], "register() hands the host ComfyUI's app to mount its own routes on"


def test_register_without_a_loaded_package_is_a_noop():
    # package_missing / outdated / broken: load() left _host None, so there is
    # nothing to mount and add_routes must carry on.
    agent_host.register(web.Application())


def test_a_register_failure_fails_the_agent_not_comfyui(monkeypatch, caplog):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    monkeypatch.setattr(agent_host._host, "register", _raise)
    with caplog.at_level(logging.INFO):
        agent_host.register(object())  # a broken wheel must not end add_routes
    assert agent_host.feature_flag() == {"state": "failed", "reason": "unknown"}
    assert feature_flags.get_server_features()["agent"] == {"state": "failed", "reason": "unknown"}
    assert "[agent-event] agent_error reason=unknown" in _agent_records(caplog)


def test_start_does_not_run_the_host_after_a_register_failure(monkeypatch):
    # register() raising sets _failure while _host stays set. start() must bail
    # out instead of spawning an agent whose routes were never mounted.
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    monkeypatch.setattr(agent_host._host, "register", _raise)
    agent_host.register(object())
    sent = []
    agent_host.start(SimpleNamespace(loop=None, send_sync=lambda event, data: sent.append(data)), "http", "127.0.0.1", 8188)
    assert agent_host._host.started is None, "start() must not call the host after register() failed"
    assert sent == []
    assert agent_host.feature_flag() == {"state": "failed", "reason": "unknown"}


@pytest.mark.parametrize("raises", [None, RuntimeError, SystemExit])
def test_stop_stops_the_host(monkeypatch, raises):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    if raises:
        def stop(timeout=10.0):
            agent_host._host.stopped += 1
            raise raises()

        monkeypatch.setattr(agent_host._host, "stop", stop)
    agent_host.stop()
    assert agent_host._host.stopped == 1


def test_start_runs_the_host_off_the_event_loop(monkeypatch):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    real_start = agent_host._host.start
    released = threading.Event()

    def slow_start(**kwargs):
        released.wait(5)
        real_start(**kwargs)

    monkeypatch.setattr(agent_host._host, "start", slow_start)
    loop = asyncio.new_event_loop()
    try:
        began = time.monotonic()
        agent_host.start(SimpleNamespace(loop=loop, send_sync=lambda event, data: None), "http", "127.0.0.1", 8188)
        assert time.monotonic() - began < 0.5, "start() doesn't run the host on the event loop"
        released.set()
        loop.run_until_complete(asyncio.wait_for(_until(lambda: agent_host._host.started), 5))
    finally:
        loop.close()


def _ready_host(monkeypatch):
    host = FakeHost()
    host.state["state"] = "ready"
    _entry_points(monkeypatch, {"v1": lambda: host})
    assert agent_host.load() is True
    return host


def test_outdated_frontend_warns_and_is_reported_alongside_the_host_state(monkeypatch, caplog):
    host = _ready_host(monkeypatch)
    with caplog.at_level(logging.INFO):
        agent_host.check_frontend("1.57.6", "Comfy-Org/ComfyUI_frontend@1.59.0")

    assert agent_host.feature_flag() == {"state": "ready", "frontend_outdated": True}
    assert feature_flags.SERVER_FEATURE_FLAGS["agent"] == {"state": "ready", "frontend_outdated": True}
    warning = next(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)
    assert "1.57.6" in warning and "Comfy-Org/ComfyUI_frontend@1.59.0" in warning and agent_host.MIN_FRONTEND_VERSION in warning
    assert "[agent-event] frontend_outdated served=1.57.6 pinned=Comfy-Org/ComfyUI_frontend@1.59.0" in _agent_records(caplog)

    host.state.update(state="failed", reason="crashed")  # later host changes keep the note
    assert agent_host.feature_flag() == {"state": "failed", "reason": "crashed", "frontend_outdated": True}


def test_old_pin_that_loaded_says_to_pin_newer(monkeypatch, caplog):
    _ready_host(monkeypatch)
    with caplog.at_level(logging.WARNING):
        agent_host.check_frontend("1.57.0", "Comfy-Org/ComfyUI_frontend@v1.57.0")
    assert "pin a newer version" in caplog.text and "did not load" not in caplog.text


def test_outdated_default_frontend_says_to_update_the_package(monkeypatch, caplog):
    _ready_host(monkeypatch)
    with caplog.at_level(logging.WARNING):
        agent_host.check_frontend("1.57.6", None)
    assert "update comfyui-frontend-package" in caplog.text


@pytest.mark.parametrize("selector", ["latest", "prerelease"])
def test_old_frontend_from_a_selector_pin_is_not_called_a_load_failure(monkeypatch, caplog, selector):
    _ready_host(monkeypatch)
    pin = f"Comfy-Org/ComfyUI_frontend@{selector}"
    with caplog.at_level(logging.WARNING):
        agent_host.check_frontend("1.57.0", pin)
    assert "did not load" not in caplog.text
    assert f"{pin} gave 1.57.0" in caplog.text and agent_host.MIN_FRONTEND_VERSION in caplog.text
    assert agent_host.feature_flag() == {"state": "ready", "frontend_outdated": True}


@pytest.mark.parametrize("pin", ["Comfy-Org/ComfyUI_frontend@latest", "Comfy-Org/ComfyUI_frontend@prerelease", "Comfy-Org/ComfyUI_frontend@1.59.0", "Comfy-Org/ComfyUI_frontend@v1.57.6"])
def test_bundled_fallback_is_not_attributed_to_the_pin(monkeypatch, caplog, pin):
    _ready_host(monkeypatch)
    with caplog.at_level(logging.WARNING):
        agent_host.check_frontend("1.57.6", pin, bundled=True)
    assert f"check the log above for why {pin} did not load" in caplog.text
    assert "gave" not in caplog.text and "pin a newer version" not in caplog.text


@pytest.mark.parametrize("served", ["1.58.1", "1.59.0", "1.59.0.dev2", "2.0.0"])
def test_supported_frontend_is_not_flagged(monkeypatch, served):
    _ready_host(monkeypatch)
    agent_host.check_frontend(served, None)
    assert agent_host.feature_flag() == {"state": "ready"}


@pytest.mark.parametrize("served", ["1.58.0", "1.58.1.dev0", "1.58.1rc1"])
def test_builds_before_the_minimum_are_flagged(monkeypatch, served):
    _ready_host(monkeypatch)
    agent_host.check_frontend(served, None)
    assert agent_host.feature_flag() == {"state": "ready", "frontend_outdated": True}


@pytest.mark.parametrize("served", [None, "not-a-version"])
def test_unknown_frontend_version_is_not_flagged(monkeypatch, served):
    _ready_host(monkeypatch)
    agent_host.check_frontend(served, None)
    assert agent_host.feature_flag() == {"state": "ready"}


def test_no_frontend_warning_when_the_agent_failed_to_load(monkeypatch, caplog):
    _entry_points(monkeypatch, {})
    assert agent_host.load() is False
    caplog.clear()
    with caplog.at_level(logging.INFO):
        agent_host.check_frontend("1.57.6", None)
    assert agent_host.feature_flag() == {"state": "failed", "reason": "package_missing"}
    assert "too old" not in caplog.text and not _agent_records(caplog)


def test_default_version_argument_counts_as_no_pin(monkeypatch, caplog):
    _ready_host(monkeypatch)
    with caplog.at_level(logging.WARNING):
        agent_host.check_frontend("1.57.6", DEFAULT_VERSION_STRING, None)
    assert "update comfyui-frontend-package" in caplog.text
    assert DEFAULT_VERSION_STRING not in caplog.text


def test_custom_frontend_root_is_not_checked(monkeypatch, caplog):
    _ready_host(monkeypatch)
    with caplog.at_level(logging.INFO):
        agent_host.check_frontend("1.57.6", "Comfy-Org/ComfyUI_frontend@1.59.0", "/srv/my-frontend")
    assert agent_host.feature_flag() == {"state": "ready"}
    assert "too old" not in caplog.text and not _agent_records(caplog)


@pytest.mark.parametrize("eps", [{}, {"v9": FakeHost}])
def test_the_install_hint_upgrades_from_agent_requirements(monkeypatch, caplog, eps):
    # agent_requirements.txt names the package without a version, so a plain
    # `pip install -r` leaves an old or placeholder comfy-agent in place.
    # Quoted: Windows profile paths often contain spaces.
    root = os.path.join(os.path.abspath(os.sep), "Users", "First Last", "ComfyUI")
    monkeypatch.setattr(folder_paths, "__file__", os.path.join(root, "folder_paths.py"))
    _entry_points(monkeypatch, eps)
    with caplog.at_level(logging.WARNING):
        agent_host.load()
    req = os.path.join(root, "agent_requirements.txt")
    assert any(f'pip install -U -r "{req}"' in r.getMessage() for r in caplog.records)


# Same-session activation: ComfyUI fronts the agent's routes itself and forwards
# to a host that has handle(), so an agent installed after startup can start
# without a restart.


class HandlingHost(FakeHost):
    def __init__(self):
        super().__init__()
        self.handled = []

    async def handle(self, request):
        self.handled.append(request.path_qs)
        return web.json_response({"agent": request.path_qs})


def _server(sent):
    return SimpleNamespace(loop=None, send_sync=lambda event, data: sent.append((event, data)))


async def _client(app):
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def _run(coro):
    return asyncio.run(coro)


def test_a_host_with_handle_is_fronted_by_comfyuis_routes(monkeypatch):
    _entry_points(monkeypatch, {"v1": HandlingHost})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)
    assert agent_host._host.registered == [], "a host with handle() does not mount its own routes"

    async def go():
        client = await _client(app)
        try:
            for path in ("/api/agent", "/api/agent/sessions?x=1", "/api/workflows", "/api/workflows/a/b"):
                resp = await client.get(path)
                assert resp.status == 200 and (await resp.json()) == {"agent": path}
            assert (await client.get("/api/agentx")).status == 404
        finally:
            await client.close()

    _run(go())


def test_a_host_without_handle_keeps_the_register_path(monkeypatch):
    _entry_points(monkeypatch, {"v1": FakeHost})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)
    assert agent_host._host.registered == [app]
    assert not any(getattr(r, "canonical", "").startswith("/internal/agent") for r in app.router.resources())
    assert agent_host.activate() == {"state": "starting"}, "no activation without ComfyUI's own routes"


def test_with_no_package_the_routes_answer_503_with_the_reason(monkeypatch):
    _entry_points(monkeypatch, {})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)

    async def go():
        client = await _client(app)
        try:
            resp = await client.get("/api/agent/sessions")
            assert resp.status == 503
            assert await resp.json() == {"state": "failed", "reason": "package_missing"}
        finally:
            await client.close()

    _run(go())


def test_install_progress_is_published_while_the_package_is_missing(monkeypatch):
    _entry_points(monkeypatch, {})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)
    sent = []
    agent_host.start(_server(sent), "http", "127.0.0.1", 8188)

    async def go():
        client = await _client(app)
        try:
            resp = await client.post(agent_host.PROGRESS_PATH, json={"progress": 40})
            assert resp.status == 200 and await resp.json() == {"state": "installing", "progress": 40}
            resp = await client.get("/api/agent/x")
            assert resp.status == 503 and resp.headers.get("Retry-After") == "2"
            assert (await client.post(agent_host.PROGRESS_PATH, json={"progress": 140})).status == 400
            assert (await client.post(agent_host.PROGRESS_PATH, json={"progress": True})).status == 400
            assert (await client.post(agent_host.PROGRESS_PATH, data="nope")).status == 400
            assert (await client.post(agent_host.PROGRESS_PATH, json={})).status == 400, "a missing key does not clear progress"
        finally:
            await client.close()

    _run(go())
    assert sent == [("agent_status", {"state": "installing", "progress": 40})]
    assert feature_flags.get_server_features()["agent"] == {"state": "installing", "progress": 40}


@pytest.mark.parametrize("headers", [{"Origin": "http://127.0.0.1:8188"}, {"Origin": "https://evil.example"}, {"Sec-Fetch-Site": "same-origin"}])
@pytest.mark.parametrize("path", [agent_host.ACTIVATE_PATH, agent_host.PROGRESS_PATH])
def test_browser_pages_cannot_drive_activation(monkeypatch, headers, path):
    _entry_points(monkeypatch, {})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)

    async def go():
        client = await _client(app)
        try:
            assert (await client.post(path, json={"progress": 1}, headers=headers)).status == 403
        finally:
            await client.close()

    _run(go())
    assert agent_host.feature_flag() == {"state": "failed", "reason": "package_missing"}


def test_a_host_installed_after_startup_activates_without_a_restart(monkeypatch):
    _entry_points(monkeypatch, {})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)
    sent = []
    agent_host.start(_server(sent), "http", "0.0.0.0", 8188)
    agent_host.report_install_progress(90)
    _entry_points(monkeypatch, {"v1": HandlingHost})  # the installer finished

    async def go():
        client = await _client(app)
        try:
            resp = await client.post(agent_host.ACTIVATE_PATH)
            assert resp.status == 200 and await resp.json() == {"state": "starting"}
            resp = await client.get("/api/agent/sessions")
            assert resp.status == 200 and await resp.json() == {"agent": "/api/agent/sessions"}
        finally:
            await client.close()

    _run(go())
    host = agent_host._host
    assert host.started["comfy_url"] == "http://127.0.0.1:8188"
    assert sent[-1] == ("agent_status", {"state": "starting"})
    host.state = {"state": "ready", "url": None, "reason": None}
    host.on_change()
    assert sent[-1] == ("agent_status", {"state": "ready"})
    assert agent_host.activate() == {"state": "ready"}, "a running host is left alone"
    assert agent_host._host is host and host.stopped == 0


def test_activation_replaces_a_host_that_could_not_find_its_tools(monkeypatch):
    first = HandlingHost()
    first.state = {"state": "failed", "url": None, "reason": "not_found"}
    _entry_points(monkeypatch, {"v1": lambda: first})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    assert agent_host.report_install_progress(10) == {"state": "installing", "progress": 10}
    _entry_points(monkeypatch, {"v1": HandlingHost})
    assert agent_host.activate() == {"state": "starting"}
    assert first.stopped == 1, "the old host releases the agent store"
    assert agent_host._host is not first and agent_host._host.started is not None


def test_activating_a_host_without_handle_asks_for_a_restart(monkeypatch, caplog):
    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    _entry_points(monkeypatch, {"v1": FakeHost})
    with caplog.at_level(logging.INFO):
        assert agent_host.activate() == {"state": "failed", "reason": "restart_required"}
    assert agent_host._host.started is None
    assert "[agent-event] agent_error reason=restart_required" in _agent_records(caplog)


def test_activation_with_the_package_still_missing_reports_it(monkeypatch):
    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    assert agent_host.activate() == {"state": "failed", "reason": "package_missing"}


def test_a_status_that_exits_does_not_escape_progress_or_activation(monkeypatch):
    first = HandlingHost()
    _entry_points(monkeypatch, {"v1": lambda: first})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    monkeypatch.setattr(first, "status", _exit)
    assert agent_host.report_install_progress(40) == {"state": "failed", "reason": "unknown"}
    monkeypatch.setattr(agent_host, "_failure", None)
    _entry_points(monkeypatch, {"v1": HandlingHost})
    assert agent_host.activate() == {"state": "starting"}
    assert first.stopped == 1 and agent_host._host is not first


@pytest.mark.parametrize("body", ["[1]", '"x"', "null"])
def test_progress_needs_an_object(monkeypatch, body):
    _entry_points(monkeypatch, {})
    agent_host.load()
    app = web.Application()
    agent_host.register(app)

    async def go():
        client = await _client(app)
        try:
            resp = await client.post(agent_host.PROGRESS_PATH, data=body, headers={"Content-Type": "application/json"})
            assert resp.status == 400
        finally:
            await client.close()

    _run(go())


def test_a_host_activated_late_gets_the_frontend_check(monkeypatch, caplog):
    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.check_frontend("1.50.0", None)
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    _entry_points(monkeypatch, {"v1": HandlingHost})
    with caplog.at_level(logging.WARNING):
        assert agent_host.activate() == {"state": "starting", "frontend_outdated": True}
    assert "too old for the agent panel" in caplog.text


def test_shutdown_stops_activation_from_starting_a_host(monkeypatch):
    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    agent_host.stop()
    _entry_points(monkeypatch, {"v1": HandlingHost})
    assert agent_host.activate() == {"state": "failed", "reason": "package_missing"}
    assert agent_host._host is None


def test_shutdown_waits_for_an_activation_in_flight(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class SlowHost(HandlingHost):
        def start(self, **kwargs):
            entered.set()
            release.wait(5)
            super().start(**kwargs)

    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    _entry_points(monkeypatch, {"v1": SlowHost})
    activating = threading.Thread(target=agent_host.activate)
    activating.start()
    assert entered.wait(5)
    stopping = threading.Thread(target=agent_host.stop)
    stopping.start()
    time.sleep(0.1)
    assert stopping.is_alive(), "shutdown waits for the activation"
    release.set()
    activating.join(5)
    stopping.join(5)
    assert agent_host._host.stopped == 1, "the host activation started is the one stopped"


def test_an_activation_that_outlasts_the_shutdown_wait_starts_no_host(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    real_load = agent_host.load

    def slow_load():
        entered.set()
        release.wait(5)
        return real_load()

    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    _entry_points(monkeypatch, {"v1": HandlingHost})
    monkeypatch.setattr(agent_host, "load", slow_load)
    monkeypatch.setattr(agent_host, "_STOP_WAIT", 0.05)
    activating = threading.Thread(target=agent_host.activate)
    activating.start()
    assert entered.wait(5)
    agent_host.stop()  # gives up waiting while load() is still running
    release.set()
    activating.join(5)
    assert agent_host._host.started is None, "no host starts after shutdown"


def test_a_host_started_while_shutdown_gave_up_is_stopped(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class SlowHost(HandlingHost):
        def start(self, **kwargs):
            entered.set()
            release.wait(5)
            super().start(**kwargs)

    _entry_points(monkeypatch, {})
    agent_host.load()
    agent_host.register(web.Application())
    agent_host.start(_server([]), "http", "127.0.0.1", 8188)
    _entry_points(monkeypatch, {"v1": SlowHost})
    monkeypatch.setattr(agent_host, "_STOP_WAIT", 0.05)
    activating = threading.Thread(target=agent_host.activate)
    activating.start()
    assert entered.wait(5)
    agent_host.stop()
    before = agent_host._host.stopped
    release.set()
    activating.join(5)
    assert not activating.is_alive()
    assert agent_host._host.stopped == before + 1, "the activation stops the host it started after shutdown"
