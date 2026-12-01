"""Small live queue snapshot for the phone, including work submitted from the PC."""
import asyncio
import logging
import sqlite3
import time
from contextlib import closing
from functools import wraps
from pathlib import Path

import folder_paths
from aiohttp import web
from comfy_execution.progress import NodeState, get_progress_state


def describe(item):
    _, job_id, graph, extra, outputs = item[:5]
    types = {node.get("class_type") for node in graph.values()}
    if "ConcatenateVideo" in types and ("MiniMaxH3ImageToVideo" in types or "H3ContinuationConditioning" in types):
        title = "H3 영상 이어가기"
    elif "H3DirectPOVConditioning" in types:
        title = "H3 영상 생성"
    elif "Krea2EditModelPatch" in types:
        title = "Krea 2 이미지 편집"
    elif "TextEncodeQwenImage21" in types:
        title = "Qwen 이미지 편집"
    elif "MiniMaxH3ImageConditioning" in types or "PH3ImageConditioning" in types:
        title = "H3 이미지 편집" if str(extra.get("phone_studio_edit_engine") or "") == "h3" else "H3 이미지 생성"
    elif "ConditioningKrea2Rebalance" in types:
        title = "Krea 2 이미지 생성"
    else:
        names = [graph.get(key, {}).get("class_type") for key in outputs]
        title = next((name for name in names if name), "ComfyUI 작업")
    return {"id": job_id, "title": title, "submitted": extra.get("create_time"),
            "brief": str(extra.get("phone_studio_brief") or "")[:100]}


def stages(job_id, registry):
    if registry.prompt_id != job_id:
        return []
    result = []
    for key, state in registry.nodes.copy().items():
        state = state.copy()
        if state["state"] != NodeState.Running:
            continue
        node = registry.dynprompt.get_node(key) if registry.dynprompt.has_node(key) else {}
        name = (node.get("_meta") or {}).get("title") or node.get("class_type") or f"노드 {key}"
        result.append({"name": name, "value": state["value"], "max": state["max"]})
    return result


def failure_db():
    db = sqlite3.connect(Path(folder_paths.get_user_directory()) / "phone_studio_failures.sqlite3")
    db.execute("""CREATE TABLE IF NOT EXISTS failures
               (id TEXT PRIMARY KEY, title TEXT, ended INTEGER, node TEXT, reason TEXT)""")
    return db


def save_failure(item, messages):
    if any(event == "execution_interrupted" for event, _ in messages):
        return
    error = next((data for event, data in reversed(messages) if event == "execution_error"), {})
    job = describe(item)
    node = str(error.get("node_type") or "")
    if error.get("node_id") is not None:
        node = f"#{error['node_id']} {node}".strip()
    reason = str(error.get("exception_message") or error.get("exception_type") or "서버에 상세 오류가 기록되지 않았습니다.").strip()
    with closing(failure_db()) as db, db:
        db.execute("INSERT OR IGNORE INTO failures VALUES (?, ?, ?, ?, ?)",
                   (job["id"], job["title"], error.get("timestamp") or int(time.time()*1000), node, reason))


def archive_queue_failures(queue):
    finish = queue.task_done

    @wraps(finish)
    def record(item_id, history_result, status, process_item=None):
        # The queued prompt is removed by task_done. Capture only the failed job before that.
        if status and status.status_str == "error":
            try:
                with queue.mutex:
                    item = queue.currently_running[item_id]
                save_failure(item, status.messages)
            except Exception:
                logging.exception("Could not save the mobile studio failure record")
        return finish(item_id, history_result, status, process_item)

    queue.task_done = record


def recent_failures(limit):
    with closing(failure_db()) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM failures ORDER BY ended DESC, id DESC LIMIT ?", (limit + 1,)).fetchall()
    return {"jobs": [dict(r) for r in rows[:limit]], "more": len(rows) > limit}


def register_queue(routes, server):
    archive_queue_failures(server.prompt_queue)

    @routes.get("/mobile/failures")
    async def failures(request):
        try:
            limit = max(1, int(request.query.get("limit", 3)))
        except (ValueError, OverflowError):
            raise web.HTTPBadRequest()
        result = await asyncio.to_thread(recent_failures, min(limit, 2**31 - 1))
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    @routes.get("/mobile/queue")
    async def snapshot(request):
        running, pending = server.prompt_queue.get_current_queue_volatile()
        registry = get_progress_state()
        return web.json_response({
            "running": [dict(describe(item), stages=stages(item[1], registry)) for item in running],
            "pending": [describe(item) for item in sorted(pending, key=lambda row: (row[0], row[1]))]
        }, headers={"Cache-Control": "no-store"})

    @routes.post("/mobile/queue/cancel")
    async def cancel(request):
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        body = await request.json()
        job_id = body.get("id") if isinstance(body, dict) else None
        if not isinstance(job_id, str) or not job_id:
            raise web.HTTPBadRequest()
        # Match inside the queue lock. A promoted job can never be interrupted here.
        removed = server.prompt_queue.delete_queue_item(lambda item: item[1] == job_id)
        return web.json_response({"removed": removed})
