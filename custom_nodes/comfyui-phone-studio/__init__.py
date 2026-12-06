"""Same-origin phone workspace for the selected Frame Studio workflows."""
import asyncio
import hashlib
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

from aiohttp import web
import folder_paths
from server import PromptServer
from .media_library import MOVIES, PICTURES, register
from .phone_queue import register_queue
from .phone_projects import register as register_projects
from .krea_detail import register_detail
from .h3_image_prompt import register as register_h3_image_prompt
from .h3_queued_image_writer import H3QueuedImagePromptWriter
from .prompt_reuse import CACHE_NODE, PromptReuse, attach_cache

ROOT = Path(__file__).parent
ROUTES = PromptServer.instance.routes
NODE_CLASS_MAPPINGS = {
    CACHE_NODE: PromptReuse,
    "H3QueuedImagePromptWriter": H3QueuedImagePromptWriter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3QueuedImagePromptWriter": "Gemma4 · 예약 이미지 프롬프트",
}
CONFIG_KEYS = {"image", "image_h3", "video", "extend", "edit", "edit_qwen", "edit_h3", "face_fix"}
PromptServer.instance.add_on_prompt_handler(attach_cache)
register(ROUTES)
register_projects(ROUTES)
register_queue(ROUTES, PromptServer.instance)
register_detail(ROUTES, PromptServer.instance)
register_h3_image_prompt(ROUTES)


@ROUTES.get("/mobile")
async def mobile(request):
    return web.FileResponse(ROOT / "index.html", headers={"Cache-Control":"no-cache"})


@ROUTES.get("/mobile/")
async def mobile_slash(_request):
    raise web.HTTPFound("/mobile")


@ROUTES.get("/mobile/health")
async def health(_request):
    # Lightweight probe for the phone UI. Avoids mistaking Tailscale 502 HTML for a vague connection error.
    return web.json_response({"ok": True, "service": "phone-studio"}, headers={"Cache-Control": "no-store"})


@ROUTES.get("/mobile/{asset:studio.css|studio.mjs}")
async def asset(request):
    return web.FileResponse(ROOT / request.match_info["asset"], headers={"Cache-Control":"no-cache"})


@ROUTES.get("/mobile/config/{key:image|image_h3|video|extend|edit|edit_qwen|edit_h3|face_fix}")
async def template(request):
    key = request.match_info["key"]
    if key not in CONFIG_KEYS:
        raise web.HTTPNotFound()
    data = json.loads((ROOT/"templates"/(key+".json")).read_text(encoding="utf8"))
    path = Path(folder_paths.get_user_directory())/"default/workflows"/(data["name"]+".json")
    # Apply subsequent desktop widget edits by name. Topology is compiled by the desktop UI.
    # Phone-only templates use non-hex placeholders and skip this merge.
    digest = data.get("sha256") or ""
    if path.is_file() and len(digest) == 64 and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        wf = json.loads(path.read_text(encoding="utf-8-sig"))
        for n in wf["nodes"]:
            target = data["graph"].get(str(n["id"]))
            if target and target["class_type"] == n["type"]:
                for name,value in (n.get("widgets_values_named") or {}).items():
                    if name in target["inputs"] and not isinstance(target["inputs"][name],list) and value is not None:
                        target["inputs"][name] = value
    return web.json_response({"name":data["name"],"graph":data["graph"]})


def library(kind, area):
    root = Path(folder_paths.get_input_directory() if area=="input" else folder_paths.get_output_directory()).resolve()
    extensions = PICTURES if kind=="image" else MOVIES
    # Top level for inputs so even ComfyUI's non-recursive LoadVideo picker accepts them.
    files = root.iterdir() if area=="input" else root.rglob("*")
    items = []
    for f in files:
        if f.suffix.lower() in extensions and f.is_file() and f.resolve().is_relative_to(root):
            items.append((f.stat().st_mtime, f.relative_to(root).as_posix()))
    return [name for _,name in sorted(items,reverse=True)[:120]]


@ROUTES.get("/mobile/library")
async def media(request):
    kind, area = request.query.get("kind"), request.query.get("area")
    if kind not in {"image","video"} or area not in {"input","output"}:
        raise web.HTTPBadRequest()
    return web.json_response(await asyncio.to_thread(library,kind,area))


@ROUTES.post("/mobile/use-output")
async def reuse(request):
    name = (await request.json()).get("name")
    if not isinstance(name,str):
        raise web.HTTPBadRequest()
    root = Path(folder_paths.get_output_directory()).resolve()
    src = (root/name).resolve()
    if not src.is_relative_to(root) or not src.is_file() or src.suffix.lower() not in PICTURES | MOVIES:
        raise web.HTTPNotFound()
    dest = Path(folder_paths.get_input_directory())/("phone_"+uuid4().hex+src.suffix.lower())
    try:
        os.link(src,dest)
    except OSError:
        await asyncio.to_thread(shutil.copyfile,src,dest)
    return web.json_response({"name":dest.name})
