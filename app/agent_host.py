"""Loads the optional comfy-agent package and fronts it to ComfyUI.

ComfyUI owns a thin v1 contract and nothing more: it discovers the
``comfyui.agent`` "v1" entry point, creates the host, hands it the live aiohttp
app once (``register(app)``) so the host mounts its own routes on ComfyUI's
origin, starts it after the server is listening, stops it on shutdown, and
publishes the host's state as the ``agent`` feature flag plus an ``agent_status``
websocket message on every change. Everything else -- the agent process, its
storage, restarts, the proxy and the loopback/same-origin trust boundary --
lives in the package.

A v1 host must provide:
    register(app) -> None
    start(*, comfy_url: str, comfy_path: str, logger, on_change=None) -> None
    stop(timeout: float = ...) -> None
    status() -> {"state": "starting"|"ready"|"failed", "reason": str | None, ...}
and may provide:
    async handle(request) -> web.StreamResponse

When the host has ``handle`` (or no host loaded at startup), ComfyUI mounts its
own stable /api/agent and /api/workflows routes and forwards to the host, so an
agent installed after startup can be activated without a restart (see
``activate()``). A host without ``handle`` keeps the ``register(app)`` path.
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import ipaddress
import logging
import os
import threading
from types import SimpleNamespace

from aiohttp import web
from packaging.version import InvalidVersion, Version

import folder_paths
from comfy.cli_args import DEFAULT_VERSION_STRING
from comfy_api import feature_flags

ENTRY_POINT_GROUP = "comfyui.agent"
PROTOCOL = "v1"
# The first frontend that mounts the agent panel from the `agent` feature flag.
MIN_FRONTEND_VERSION = "1.58.1"

_host = None
# Set when loading or starting the host failed, so the flag reports why rather
# than leaving the agent looking switched off.
_failure = None
# feature_flag() can be read on every connection; log a raising status() once.
_status_logged = False
# Set when the served frontend predates the agent panel. The host keeps running.
_frontend_outdated = False
# True once ComfyUI's own routes front the agent (the host is reached through
# handle()); False when the host mounted its routes itself via register(app).
_dispatching = False
# Install progress (0-100) reported by the installer while no host is running.
_install_progress = None
# What start() was called with, so activate() can start a host loaded later.
_start_args = None
# check_frontend()'s arguments, so a host activated later is checked too.
_frontend_args = None
# Set once shutdown begins; activation then starts nothing new.
_stopped = False
# Set when shutdown stopped waiting for an activation; that activation then
# stops the host it started itself.
_stop_gave_up = False
_activate_lock = threading.Lock()
# How long shutdown waits for an in-flight activation before stopping anyway.
_STOP_WAIT = 30.0

_ROUTES = ("/api/agent", "/api/workflows")
ACTIVATE_PATH = "/internal/agent/activate"
PROGRESS_PATH = "/internal/agent/install-progress"


def emit_event(event, /, **fields) -> None:
    logging.info(" ".join([f"[agent-event] {event}", *(f"{k}={v}" for k, v in fields.items() if v is not None)]))


def load() -> bool:
    """Find and create the agent host. Reports why when it can't; nothing about
    the installed package can stop ComfyUI from starting."""
    global _host, _failure
    try:
        entry_points = {ep.name: ep for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)}
        if PROTOCOL not in entry_points:
            # Some comfy-agent is installed (other protocols present) -> "update";
            # nothing there -> "install". The file names the package without a
            # version, so only `-U` moves an old or placeholder install.
            req = os.path.join(os.path.dirname(os.path.abspath(folder_paths.__file__)), "agent_requirements.txt")
            install = f'pip install -U -r "{req}"'
            if entry_points:
                logging.warning(f"The installed comfy-agent offers agent protocols {sorted(entry_points)}; this ComfyUI needs {PROTOCOL}. Update it with `{install}` to use the agent.")
                _failure = {"state": "failed", "reason": "outdated"}
                emit_event("agent_error", reason="outdated")
            else:
                logging.warning(f"`--enable-agent` was passed but the comfy-agent package is not installed, so the agent is disabled. Install it with `{install}`.")
                _failure = {"state": "failed", "reason": "package_missing"}
                emit_event("package_missing")
            _publish_flag()
            return False
        host = entry_points[PROTOCOL].load()()
        if not all(callable(getattr(host, name, None)) for name in ("start", "stop", "status", "register")):
            raise TypeError(f"the {PROTOCOL} entry point returned {type(host).__name__}, not an agent host")
        _host = host
    except (Exception, SystemExit):  # a broken wheel may exit; that must not end ComfyUI's startup
        logging.exception("Could not load the local agent; it is disabled.")
        _failure = {"state": "failed", "reason": "unknown"}
        emit_event("agent_error", reason="unknown")
        _publish_flag()
        return False
    _publish_flag()  # reads status(), which disables a host that exits
    return _failure is None


def check_frontend(served: str | None, pinned: str | None, front_end_root: str | None = None, bundled: bool | None = None) -> None:
    """Report a frontend too old to show the agent panel, so a page with no Agent
    button isn't the only sign of it. `served` is None when the version is unknown;
    `pinned` is the --front-end-version argument and `front_end_root` the
    --front-end-root one. `bundled` says whether the served frontend is the one in
    comfyui-frontend-package (a pin that fell back to it did not load); None means
    unknown. A custom root has no version to compare. The host's state
    is left alone: it describes the host, and a newer frontend can still use it."""
    global _frontend_outdated, _frontend_args
    _frontend_args = (served, pinned, front_end_root, bundled)
    if _failure is not None or _host is None or served is None or front_end_root is not None:
        return
    if pinned == DEFAULT_VERSION_STRING:
        pinned = None
    try:
        if Version(served) >= Version(MIN_FRONTEND_VERSION):
            return
    except InvalidVersion:
        return
    selector = pinned.rpartition("@")[2] if pinned else ""
    is_selector = selector in ("latest", "prerelease")
    loaded = (not bundled) if bundled is not None else (is_selector or selector.lstrip("v") == served)
    if not pinned:
        cause = "update comfyui-frontend-package"
    elif loaded and is_selector:
        cause = f"{pinned} gave {served}, so pin {MIN_FRONTEND_VERSION} or newer instead"
    elif loaded:
        cause = f"pin a newer version than {pinned}"
    else:
        cause = f"check the log above for why {pinned} did not load"
    logging.warning(f"Frontend {served} is too old for the agent panel, which needs {MIN_FRONTEND_VERSION} or newer, so it won't appear: {cause}.")
    _frontend_outdated = True
    emit_event("frontend_outdated", served=served, pinned=pinned)
    _publish_flag()


def register(app) -> None:
    """Front the agent's API routes on ComfyUI's aiohttp ``app``.

    ComfyUI calls this once while it registers its routes (before the router
    freezes). A host with ``handle`` -- or no host at all yet -- gets ComfyUI's
    own stable routes that forward to whatever host is active, so ``activate()``
    can bring up an agent installed after startup. An older host without
    ``handle`` mounts its routes itself (``register(app)``) as before. A failure
    here disables the agent, not ComfyUI's startup."""
    global _failure, _dispatching
    if _host is not None and _failure is None and not callable(getattr(_host, "handle", None)):
        try:
            _host.register(app)
        except (Exception, SystemExit):  # a broken wheel must not end ComfyUI's startup
            logging.exception("The local agent's routes could not be registered; it is disabled.")
            _failure = {"state": "failed", "reason": "unknown"}
            emit_event("agent_error", reason="unknown")
            _publish_flag()
        return
    for prefix in _ROUTES:
        app.router.add_route("*", prefix, _dispatch)
        app.router.add_route("*", prefix + "/{tail:.*}", _dispatch)
    app.router.add_post(ACTIVATE_PATH, _activate_route)
    app.router.add_post(PROGRESS_PATH, _progress_route)
    _dispatching = True


async def _dispatch(request):
    """Forward to the active host, or say why there is none."""
    host = _host
    if host is not None and _failure is None and callable(getattr(host, "handle", None)):
        return await host.handle(request)
    flag = feature_flag() or {"state": "failed", "reason": "unknown"}
    return web.json_response(flag, status=503, headers={"Retry-After": "2"} if flag.get("state") == "installing" else None)


def _from_installer(request) -> bool:
    """Only a local process may drive activation: a loopback peer, and no
    browser page (browsers always send Origin or Sec-Fetch-Site on a POST)."""
    if "Origin" in request.headers or "Sec-Fetch-Site" in request.headers:
        return False
    try:
        return ipaddress.ip_address((request.remote or "").split("%", 1)[0]).is_loopback
    except ValueError:
        return False


async def _activate_route(request):
    if not _from_installer(request):
        return web.json_response({"error": "forbidden"}, status=403)
    flag = await asyncio.get_running_loop().run_in_executor(None, activate)
    return web.json_response(flag or {"state": "failed", "reason": "unknown"})


async def _progress_route(request):
    if not _from_installer(request):
        return web.json_response({"error": "forbidden"}, status=403)
    try:
        payload = await request.json()
    except ValueError:  # includes json.JSONDecodeError and a body that isn't UTF-8
        payload = None
    if not isinstance(payload, dict):
        return web.json_response({"error": "expected {\"progress\": 0-100}"}, status=400)
    if "progress" not in payload:
        return web.json_response({"error": "expected {\"progress\": 0-100}"}, status=400)
    progress = payload["progress"]
    if progress is not None and (isinstance(progress, bool) or not isinstance(progress, (int, float)) or not 0 <= progress <= 100):
        return web.json_response({"error": "progress must be 0-100 or null"}, status=400)
    return web.json_response(report_install_progress(progress))


def _waiting_for_install() -> bool:
    """No usable host because a package is still missing (the installer's job)."""
    if _host is None:
        return _failure is None or _failure.get("reason") == "package_missing"
    if _failure is not None:
        return False
    try:
        status = _host.status()
    except (Exception, SystemExit):  # feature_flag() reports a broken host; this probe only decides "installing"
        return False
    return status.get("state") == "failed" and status.get("reason") == "not_found"


def report_install_progress(progress) -> dict | None:
    """The installer reports download/install progress (None clears it). Shown
    as ``{"state": "installing", "progress": N}`` while no host can run."""
    global _install_progress
    _install_progress = None if progress is None else int(progress)
    _notify()
    return feature_flag()


def activate() -> dict | None:
    """Load and start a host installed after startup, without a restart.

    Re-reads the ``comfyui.agent`` entry points and starts the new host behind
    ComfyUI's stable routes. A running host is left alone. Needs the routes
    ComfyUI mounted itself and a host with ``handle``; otherwise the agent
    reports ``restart_required``. Blocking: call it off the event loop."""
    global _host, _failure, _install_progress, _status_logged, _start_args
    with _activate_lock:
        if not _dispatching or _stopped:
            return feature_flag()
        if _host is not None and _failure is None:
            try:
                running = _host.status().get("state") != "failed"
            except (Exception, SystemExit):  # a host that exits is replaced, not fatal
                running = False
            if running:
                return feature_flag()
        old = _host
        if old is not None:
            try:
                old.stop()  # releases its claim on the agent store
            except (Exception, SystemExit):
                logging.exception("The previous local agent could not be stopped.")
        importlib.invalidate_caches()
        _host, _failure, _status_logged, _install_progress = None, None, False, None
        emit_event("activate")
        if load():
            if not callable(getattr(_host, "handle", None)):
                logging.warning("The installed comfy-agent can't be started in this session; restart ComfyUI to use the agent.")
                _failure = {"state": "failed", "reason": "restart_required"}
                emit_event("agent_error", reason="restart_required")
            elif _start_args is not None and not _stopped:
                # Already off the event loop: run the host's start() inline here.
                server, scheme, address, port = _start_args
                start(SimpleNamespace(loop=None, send_sync=server.send_sync), scheme, address, port)
                _start_args = (server, scheme, address, port)
                if _stop_gave_up:
                    # Shutdown gave up waiting for this activation; stop what it started.
                    _stop_host()
                if _frontend_args is not None:
                    check_frontend(*_frontend_args)
        _notify()
        return feature_flag()


def _notify() -> None:
    flag = _publish_flag()
    if _start_args is not None:
        try:
            _start_args[0].send_sync("agent_status", flag)
        except Exception:
            logging.exception("Could not send the agent status.")


def start(server, scheme: str, address: str, port: int) -> None:
    """Start the loaded host once the server is listening. Main thread only."""
    global _start_args
    _start_args = (server, scheme, address, port)
    # register() may have failed after load(): _host stays set but _failure is
    # now recorded. Starting then would spawn an agent with no routes mounted
    # (claiming its data dir) while the flag reports failed, so bail out too.
    if _host is None or _failure is not None:
        return
    host = "127.0.0.1" if address in ("", "0.0.0.0") else "::1" if address == "::" else address
    comfy_url = f"{scheme}://[{host}]:{port}" if ":" in host else f"{scheme}://{host}:{port}"

    last_sent = None

    def on_change():
        # Called from the host's threads; last_sent is unsynchronized, so a race
        # costs at most one duplicate message. The host also reports changes the
        # published flag doesn't carry (e.g. its restart count), so only send
        # when the flag itself moves.
        nonlocal last_sent
        flag = _publish_flag()
        if flag != last_sent:
            last_sent = flag
            server.send_sync("agent_status", flag)

    def run():
        global _failure
        try:
            _host.start(comfy_url=comfy_url, comfy_path=os.path.dirname(os.path.abspath(folder_paths.__file__)), logger=logging.getLogger(), on_change=on_change)
        except (Exception, SystemExit):
            logging.exception("The local agent could not be started.")
            _failure = {"state": "failed", "reason": "spawn_failed"}
            emit_event("agent_error", reason="spawn_failed")
            on_change()

    # start() spawns and waits on the agent child, so keep it off the event loop.
    if server.loop is not None:
        server.loop.run_in_executor(None, run)
    else:
        run()


def stop() -> None:
    """Stop the host on shutdown. Waits for an in-flight activation so the host
    it starts is the one stopped, and no later activation starts another."""
    global _stopped, _stop_gave_up
    _stopped = True
    locked = _activate_lock.acquire(timeout=_STOP_WAIT)
    # Set before stopping: either the activation sees it after its start() and
    # stops its own host, or its start() has finished and the stop below gets it.
    _stop_gave_up = not locked
    try:
        _stop_host()
    finally:
        if locked:
            _activate_lock.release()


def _stop_host() -> None:
    if _host is not None:
        try:
            _host.stop()
        except (Exception, SystemExit):
            logging.exception("The local agent could not be stopped.")


def _publish_flag():
    """Mirror the current agent flag into the shared server feature-flag dict so
    new connections read it via ``get_server_features()``; omitted when there is
    no value. Returns the flag so callers can detect transitions."""
    flag = feature_flag()
    if flag is None:
        feature_flags.SERVER_FEATURE_FLAGS.pop("agent", None)
    else:
        feature_flags.SERVER_FEATURE_FLAGS["agent"] = flag
    return flag


def feature_flag():
    """The `agent` feature flag: the host's state, and its reason when it has one."""
    global _failure, _status_logged
    if _install_progress is not None and _waiting_for_install():
        return {"state": "installing", "progress": _install_progress}
    if _failure is not None or _host is None:
        return _failure
    try:
        status = _host.status()
        flag = {"state": status["state"]}
        if status.get("reason"):
            flag["reason"] = status["reason"]
        if _frontend_outdated:
            flag["frontend_outdated"] = True
        return flag
    except SystemExit:  # a wheel that exits is broken, not briefly unhealthy, so disable it
        logging.exception("The local agent's status could not be read; it is disabled.")
        _failure = {"state": "failed", "reason": "unknown"}
        emit_event("agent_error", reason="unknown")
        return _failure
    except Exception:
        if not _status_logged:
            _status_logged = True
            logging.exception("The local agent's status could not be read.")
        return {"state": "failed", "reason": "unknown"}
