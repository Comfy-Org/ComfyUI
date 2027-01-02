"""Named Frame Studio projects: one output folder + picker root per project."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from uuid import uuid4

from aiohttp import web
import folder_paths

PROJECTS_ROOT_NAME = "FrameStudio/Projects"
SAFE_NAME = re.compile(r"[^\w\-]+", re.UNICODE)


def projects_file() -> Path:
    return Path(folder_paths.get_user_directory()) / "default" / "phone_projects.json"


def projects_root() -> Path:
    return Path(folder_paths.get_output_directory()) / "FrameStudio" / "Projects"


def empty_state() -> dict:
    return {"active": None, "projects": []}


def load_state() -> dict:
    path = projects_file()
    if not path.is_file():
        return empty_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return empty_state()
    projects = []
    for item in data.get("projects") or []:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or "").strip()
        name = str(item.get("name") or "").strip()
        if not pid or not name:
            continue
        projects.append({
            "id": pid,
            "name": name[:80],
            "created": int(item.get("created") or 0),
        })
    active = data.get("active")
    if active is not None:
        active = str(active)
        if not any(p["id"] == active for p in projects):
            active = None
    return {"active": active, "projects": projects}


def save_state(state: dict) -> None:
    path = projects_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def project_dir(project_id: str) -> Path:
    return projects_root() / project_id


def ensure_project_dir(project_id: str) -> Path:
    folder = project_dir(project_id)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def slug_candidate(name: str) -> str:
    text = SAFE_NAME.sub("-", (name or "").strip()).strip("-").lower()
    text = re.sub(r"-{2,}", "-", text)
    if not text or text in {"con", "prn", "aux", "nul"} or len(text) > 48:
        return "p-" + uuid4().hex[:10]
    return text[:48]


def unique_id(name: str, existing: set[str]) -> str:
    base = slug_candidate(name)
    candidate = base
    n = 2
    while candidate in existing or project_dir(candidate).exists():
        candidate = f"{base}-{n}"
        n += 1
        if n > 99:
            candidate = "p-" + uuid4().hex[:10]
            break
    return candidate


def public_project(item: dict, active: str | None) -> dict:
    folder = project_dir(item["id"])
    return {
        "id": item["id"],
        "name": item["name"],
        "created": item.get("created") or 0,
        "active": item["id"] == active,
        "path": f"{PROJECTS_ROOT_NAME}/{item['id']}",
        "exists": folder.is_dir(),
    }


def active_project(state: dict | None = None) -> dict | None:
    state = state or load_state()
    active = state.get("active")
    if not active:
        return None
    for item in state["projects"]:
        if item["id"] == active:
            ensure_project_dir(item["id"])
            return public_project(item, active)
    return None


def project_roots() -> dict[str, tuple[str, Path]]:
    """Extra media-picker roots for the active project (and siblings)."""
    state = load_state()
    items = {}
    for item in state["projects"]:
        folder = ensure_project_dir(item["id"])
        label = "프로젝트 · " + item["name"]
        if item["id"] == state.get("active"):
            label = "● " + label
        items["project:" + item["id"]] = (label, folder)
    return items


def fail(status, message):
    raise status(text=json.dumps({"error": message}, ensure_ascii=False), content_type="application/json")


def register(routes):
    @routes.get("/mobile/projects")
    async def list_projects(_request):
        state = load_state()
        active = state.get("active")
        return web.json_response({
            "active": active,
            "projects": [public_project(p, active) for p in state["projects"]],
        })

    @routes.post("/mobile/projects")
    async def create_project(request):
        body = await request.json()
        name = str((body or {}).get("name") or "").strip()
        if not name:
            fail(web.HTTPBadRequest, "프로젝트 이름을 입력하세요.")
        if len(name) > 80:
            fail(web.HTTPBadRequest, "프로젝트 이름은 80자 이내로 입력하세요.")
        state = load_state()
        existing = {p["id"] for p in state["projects"]}
        pid = unique_id(name, existing)
        ensure_project_dir(pid)
        item = {"id": pid, "name": name, "created": int(time.time())}
        state["projects"].insert(0, item)
        state["active"] = pid
        save_state(state)
        return web.json_response(public_project(item, pid))

    @routes.post("/mobile/projects/select")
    async def select_project(request):
        body = await request.json()
        pid = (body or {}).get("id")
        state = load_state()
        if pid in (None, "", "none"):
            state["active"] = None
            save_state(state)
            return web.json_response({"active": None, "projects": [public_project(p, None) for p in state["projects"]]})
        pid = str(pid)
        match = next((p for p in state["projects"] if p["id"] == pid), None)
        if not match:
            fail(web.HTTPNotFound, "프로젝트를 찾을 수 없습니다.")
        ensure_project_dir(pid)
        state["active"] = pid
        save_state(state)
        return web.json_response({
            "active": pid,
            "project": public_project(match, pid),
            "projects": [public_project(p, pid) for p in state["projects"]],
        })
