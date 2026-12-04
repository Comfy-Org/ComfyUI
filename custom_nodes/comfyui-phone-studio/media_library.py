"""Media-folder browsing and previews for the phone file picker."""
import asyncio
import hashlib
import io
import json
import os
import shutil
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from uuid import uuid4

import av
from aiohttp import web
from PIL import Image, ImageOps
import folder_paths


PICTURES = {".png", ".jpg", ".jpeg", ".webp"}
MOVIES = {".mp4", ".mov", ".webm", ".mkv"}
THUMB_WORKERS = asyncio.Semaphore(2)


def settings_file():
    return Path(folder_paths.get_user_directory()) / "default" / "phone_media_folders.json"


def roots():
    items = {
        "input": ("PC 입력 폴더", Path(folder_paths.get_input_directory())),
        "output": ("생성 결과 폴더", Path(folder_paths.get_output_directory())),
    }
    try:
        from .phone_projects import project_roots
        items.update(project_roots())
    except Exception:
        # Picker must still open when project metadata is missing or unreadable.
        pass
    config = settings_file()
    if config.is_file():
        for path in json.loads(config.read_text(encoding="utf-8")):
            folder = Path(path)
            items[folder_id(folder)] = (folder.name, folder)
    return items


def folder_id(folder):
    return hashlib.sha256(os.fsencode(os.path.normcase(str(folder)))).hexdigest()[:24]


def on_this_pc(request):
    return (request.remote in {"127.0.0.1", "::1"} and
            request.url.host in {"127.0.0.1", "localhost", "::1"})


def fail(status, message):
    raise status(text=json.dumps({"error": message}, ensure_ascii=False), content_type="application/json")


def resolve(root_id, path, directory=False):
    entry = roots().get(root_id)
    if not entry or not isinstance(path, str):
        fail(web.HTTPNotFound, "폴더를 찾을 수 없습니다.")
    parts = path.split("/") if path else []
    if any(not p or p in {".", ".."} or any(c in p for c in '\\:\x00') or
           p.endswith((" ", ".")) or PureWindowsPath(p).is_reserved() for p in parts):
        fail(web.HTTPBadRequest, "폴더 경로를 확인해 주세요.")
    root = entry[1].resolve()
    target = root.joinpath(*parts).resolve()
    if not target.is_relative_to(root):
        fail(web.HTTPForbidden, "등록한 폴더 안의 파일만 열 수 있습니다.")
    if directory:
        if not target.is_dir():
            fail(web.HTTPNotFound, "폴더를 열 수 없습니다. 드라이브 연결을 확인해 주세요.")
    elif not target.is_file() or target.suffix.lower() not in PICTURES | MOVIES:
        fail(web.HTTPNotFound, "사진이나 영상을 찾을 수 없습니다.")
    return target


def contents(root_id, path, kind, search, offset):
    directory = resolve(root_id, path, directory=True)
    folders, files = [], []
    try:
        for item in directory.iterdir():
            if search not in item.name.casefold() or item.is_symlink() or (
                    getattr(item.lstat(), "st_file_attributes", 0) & 0x400):
                continue
            if item.is_dir():
                folders.append(item.name)
            elif item.suffix.lower() in (PICTURES if kind == "image" else MOVIES) and item.is_file():
                files.append((item.stat().st_mtime_ns, item.name))
    except PermissionError:
        fail(web.HTTPForbidden, "PC에서 이 폴더를 읽을 권한이 없습니다.")
    items = [{"name": n, "folder": True} for n in sorted(folders, key=str.casefold)]
    items.extend({"name": n, "v": str(t)} for t, n in sorted(files, reverse=True))
    end = offset + 48
    return {"entries": items[offset:end], "next": end if end < len(items) else None}


@lru_cache(maxsize=192)
def thumbnail(path, modified, size):
    if path.suffix.lower() in MOVIES:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            target = stream.start_time or 0
            if stream.duration and stream.time_base:
                target += min(int(1 / stream.time_base), stream.duration // 10)
                container.seek(target, stream=stream)
            frame = None
            for frame in container.decode(stream):
                if frame.pts is None or frame.pts >= target:
                    break
            if frame is None:
                container.seek(0, stream=stream)
                frame = next(container.decode(stream), None)
            if frame is None:
                raise ValueError("Empty video")
            picture = frame.to_image()
            rotation = getattr(frame, "rotation", 0)
            if rotation:
                picture = picture.rotate(rotation, expand=True)
    else:
        with Image.open(path) as original:
            original.draft("RGB", (384, 384))
            original.thumbnail((384, 384))
            picture = ImageOps.exif_transpose(original).convert("RGB")
    picture.thumbnail((384, 384))
    out = io.BytesIO()
    picture.save(out, format="JPEG", quality=82)
    return out.getvalue()


def import_media(root_id, path):
    source = resolve(root_id, path)
    dest = Path(folder_paths.get_input_directory()).resolve()
    if source.parent == dest:
        return source.name
    # Copy a snapshot. Edits to an external original cannot alter an existing workflow input.
    stamp = source.stat()
    ident = hashlib.sha256(os.fsencode(str(source)) + f"/{stamp.st_mtime_ns}/{stamp.st_size}".encode()).hexdigest()
    target = dest / ("phone_" + ident + source.suffix.lower())
    if not target.exists():
        tmp = dest / (".phone_" + uuid4().hex + ".tmp")
        try:
            shutil.copyfile(source, tmp)
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return target.name


def continuation_frame(name):
    video = resolve("input", name)
    if video.suffix.lower() not in MOVIES:
        fail(web.HTTPBadRequest, "이어갈 원본 영상을 선택하세요.")
    stat = video.stat()
    key = hashlib.sha256(os.fsencode(str(video)) + f"/{stat.st_mtime_ns}/{stat.st_size}".encode()).hexdigest()
    target = Path(folder_paths.get_input_directory()) / f"phone_end_{key}.png"
    if target.is_file():
        return target.name
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        start = stream.start_time or 0
        if stream.duration and stream.time_base:
            try:
                container.seek(start + max(0, stream.duration - int(1 / stream.time_base)), stream=stream)
            except av.FFmpegError:
                pass
        last = None
        for frame in container.decode(stream):
            last = frame
        if last is None:
            container.seek(start, stream=stream)
            for frame in container.decode(stream):
                last = frame
        if last is None:
            raise ValueError("Empty video")
        picture = last.to_image()
        if last.rotation:
            picture = picture.rotate(last.rotation, expand=True)
    temp = target.with_name(".phone_" + uuid4().hex + ".tmp")
    try:
        picture.save(temp, format="PNG")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return target.name


def register(routes):
    @routes.post("/mobile/continuation-frame")
    async def get_continuation_frame(request):
        name = (await request.json()).get("video")
        async with THUMB_WORKERS:
            try:
                result = await asyncio.to_thread(continuation_frame, name)
            except (av.FFmpegError, OSError, IndexError, ValueError):
                fail(web.HTTPUnprocessableEntity, "영상에서 마지막 프레임을 읽을 수 없습니다.")
        return web.json_response({"name": result})

    @routes.get("/mobile/folders")
    async def folders(request):
        local = on_this_pc(request)
        return web.json_response({"local": local, "roots": [
            {"id": key, "label": label, **({"path": str(path)} if local else {})}
            for key, (label, path) in roots().items()]})

    @routes.post("/mobile/folders")
    async def add_folder(request):
        if (not on_this_pc(request) or request.content_type != "application/json" or
                request.headers.get("Origin") != str(request.url.origin())):
            fail(web.HTTPForbidden, "새 PC 폴더는 PC에서 등록해 주세요.")
        value = (await request.json()).get("path")
        if not isinstance(value, str):
            fail(web.HTTPBadRequest, "PC 폴더의 전체 경로를 입력하세요.")
        raw = Path(value.strip().strip('"'))
        if not raw.is_absolute() or raw.drive.startswith("\\\\"):
            fail(web.HTTPBadRequest, "PC에 연결된 드라이브의 폴더 경로를 입력하세요.")
        folder = raw.resolve()
        if not folder.is_dir() or folder == Path(folder.anchor) or folder.drive.startswith("\\\\"):
            fail(web.HTTPBadRequest, "사진이나 영상이 있는 폴더를 지정하세요.")
        current = roots()
        for key, (_, path) in current.items():
            if path.resolve() == folder:
                return web.json_response({"id": key})
        config = settings_file()
        paths = [str(v[1]) for k, v in current.items()
                 if k not in {"input", "output"} and not str(k).startswith("project:")]
        temp = config.with_suffix(".tmp")
        temp.write_text(json.dumps([*paths, str(folder)], ensure_ascii=False), encoding="utf-8")
        temp.replace(config)
        return web.json_response({"id": folder_id(folder)})

    @routes.get("/mobile/browse")
    async def browse(request):
        q = request.query
        if q.get("kind") not in {"image", "video"}:
            raise web.HTTPBadRequest()
        try:
            offset = max(0, int(q.get("offset", 0)))
        except ValueError:
            raise web.HTTPBadRequest()
        return web.json_response(await asyncio.to_thread(contents, q.get("root"), q.get("path", ""),
                                                         q["kind"], q.get("q", "").casefold(), offset))

    @routes.get("/mobile/locate")
    async def locate(request):
        value = request.query.get("path", "").strip().strip('"')
        candidate = Path(value)
        if candidate.is_absolute() and not candidate.drive.startswith("\\\\"):
            # Compare the supplied text against the registered roots before touching the disk.
            for key, (_, base) in sorted(roots().items(), key=lambda pair: len(pair[1][1].parts), reverse=True):
                if candidate.is_relative_to(base):
                    relative = candidate.relative_to(base).as_posix()
                    path = "" if relative == "." else relative
                    resolve(key, path, directory=True)
                    return web.json_response({"root": key, "path": path})
            fail(web.HTTPNotFound, "이 위치는 PC에서 먼저 폴더로 등록해 주세요.")
        key = request.query.get("root", "input")
        path = value.replace("\\", "/").strip("/")
        resolve(key, path, directory=True)
        return web.json_response({"root": key, "path": path})

    @routes.get("/mobile/preview/{part:thumb|file}")
    async def preview(request):
        q = request.query
        path = resolve(q.get("root"), q.get("path"))
        if request.match_info["part"] == "file":
            return web.FileResponse(path, headers={"X-Content-Type-Options": "nosniff"})
        stat = path.stat()
        async with THUMB_WORKERS:
            try:
                data = await asyncio.to_thread(thumbnail, path, stat.st_mtime_ns, stat.st_size)
            except (OSError, ValueError, IndexError, StopIteration, RuntimeError):
                fail(web.HTTPUnprocessableEntity, "이 파일의 미리보기를 읽을 수 없습니다.")
        return web.Response(body=data, content_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})

    @routes.post("/mobile/import-media")
    async def use_media(request):
        data = await request.json()
        name = await asyncio.to_thread(import_media, data.get("root"), data.get("path"))
        return web.json_response({"name": name})
