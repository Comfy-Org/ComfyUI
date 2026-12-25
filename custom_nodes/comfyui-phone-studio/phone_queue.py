"""Live queue snapshot plus durable recent completed/failed results for phone studio."""
import asyncio
import json
import logging
import sqlite3
import time
from contextlib import closing
from functools import wraps
from pathlib import Path

import folder_paths
from aiohttp import web
from comfy_execution.jobs import normalize_history_item
from comfy_execution.progress import NodeState, get_progress_state

DAY_MS = 24 * 60 * 60 * 1000
ALLOWED_DAYS = {3, 7, 30}
RETENTION_DAYS = 31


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


def results_db_path():
    return Path(folder_paths.get_user_directory()) / "phone_studio_recent.sqlite3"


def results_db():
    db = sqlite3.connect(results_db_path())
    db.execute(
        """CREATE TABLE IF NOT EXISTS results
           (id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            title TEXT,
            brief TEXT,
            create_time INTEGER,
            ended INTEGER NOT NULL,
            outputs_count INTEGER,
            preview_json TEXT,
            outputs_json TEXT,
            error_json TEXT)"""
    )
    db.execute("CREATE INDEX IF NOT EXISTS results_ended ON results(ended DESC, id DESC)")
    return db


def failure_db():
    # Kept for older /mobile/failures callers; new rows also land in results.
    db = sqlite3.connect(Path(folder_paths.get_user_directory()) / "phone_studio_failures.sqlite3")
    db.execute("""CREATE TABLE IF NOT EXISTS failures
               (id TEXT PRIMARY KEY, title TEXT, ended INTEGER, node TEXT, reason TEXT)""")
    return db


def _compact_outputs(outputs):
    items = []
    if not isinstance(outputs, dict):
        return items
    for node_id, node_outputs in outputs.items():
        if not isinstance(node_outputs, dict):
            continue
        for media_type, files in node_outputs.items():
            if media_type == "animated" or not isinstance(files, list):
                continue
            for file in files:
                if not isinstance(file, dict) or not isinstance(file.get("filename"), str):
                    continue
                if file.get("type") not in ("output", "temp"):
                    continue
                name = str(file.get("filename") or "")
                if not name:
                    continue
                items.append({
                    "filename": name,
                    "subfolder": file.get("subfolder") or "",
                    "type": file.get("type") or "output",
                    "nodeId": str(node_id),
                    "mediaType": file.get("mediaType") or media_type,
                })
    return items


def _job_row_from_history(prompt_id, history_item):
    job = normalize_history_item(prompt_id, history_item, include_outputs=False)
    status = job.get("status")
    if status not in ("completed", "failed"):
        return None
    prompt_tuple = history_item.get("prompt") or ()
    extra = prompt_tuple[3] if len(prompt_tuple) > 3 and isinstance(prompt_tuple[3], dict) else {}
    graph = prompt_tuple[2] if len(prompt_tuple) > 2 and isinstance(prompt_tuple[2], dict) else {}
    outputs_ids = prompt_tuple[4] if len(prompt_tuple) > 4 else []
    title = describe((0, prompt_id, graph, extra, outputs_ids or [])).get("title") or "ComfyUI 작업"
    ended = job.get("execution_end_time") or job.get("create_time") or int(time.time() * 1000)
    create_time = job.get("create_time") or ended
    outputs = history_item.get("outputs") or {}
    preview = job.get("preview_output")
    error = job.get("execution_error")
    return {
        "id": prompt_id,
        "status": status,
        "title": title,
        "brief": str(extra.get("phone_studio_brief") or "")[:100],
        "create_time": create_time,
        "ended": ended,
        "outputs_count": int(job.get("outputs_count") or 0),
        "preview_json": json.dumps(preview, ensure_ascii=False) if preview else None,
        "outputs_json": json.dumps(_compact_outputs(outputs), ensure_ascii=False),
        "error_json": json.dumps(error, ensure_ascii=False) if error else None,
    }


def upsert_result(row):
    if not row or not row.get("id"):
        return
    with closing(results_db()) as db, db:
        db.execute(
            """INSERT INTO results
               (id, status, title, brief, create_time, ended, outputs_count, preview_json, outputs_json, error_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 status=excluded.status,
                 title=excluded.title,
                 brief=excluded.brief,
                 create_time=excluded.create_time,
                 ended=excluded.ended,
                 outputs_count=excluded.outputs_count,
                 preview_json=excluded.preview_json,
                 outputs_json=excluded.outputs_json,
                 error_json=excluded.error_json""",
            (
                row["id"], row["status"], row.get("title"), row.get("brief"),
                row.get("create_time"), row["ended"], row.get("outputs_count") or 0,
                row.get("preview_json"), row.get("outputs_json"), row.get("error_json"),
            ),
        )
        cutoff = int(time.time() * 1000) - RETENTION_DAYS * DAY_MS
        db.execute("DELETE FROM results WHERE ended < ?", (cutoff,))


def save_failure(item, messages):
    if any(event == "execution_interrupted" for event, _ in messages):
        return
    error = next((data for event, data in reversed(messages) if event == "execution_error"), {})
    job = describe(item)
    node = str(error.get("node_type") or "")
    if error.get("node_id") is not None:
        node = f"#{error['node_id']} {node}".strip()
    reason = str(error.get("exception_message") or error.get("exception_type") or "서버에 상세 오류가 기록되지 않았습니다.").strip()
    ended = error.get("timestamp") or int(time.time() * 1000)
    with closing(failure_db()) as db, db:
        db.execute("INSERT OR IGNORE INTO failures VALUES (?, ?, ?, ?, ?)",
                   (job["id"], job["title"], ended, node, reason))
    upsert_result({
        "id": job["id"],
        "status": "failed",
        "title": job["title"],
        "brief": job.get("brief") or "",
        "create_time": job.get("submitted") or ended,
        "ended": ended,
        "outputs_count": 0,
        "preview_json": None,
        "outputs_json": "[]",
        "error_json": json.dumps(error, ensure_ascii=False) if error else None,
    })


def save_completed_result(item, history_result, status):
    if status is None or getattr(status, "status_str", None) != "success" or not item:
        return
    prompt_id = item[1]
    history_item = {
        "prompt": item,
        "outputs": (history_result or {}).get("outputs") or {},
        "meta": (history_result or {}).get("meta") or {},
        "status": {
            "status_str": "success",
            "completed": True,
            "messages": list(getattr(status, "messages", []) or []),
        },
    }
    row = _job_row_from_history(prompt_id, history_item)
    if row:
        upsert_result(row)


def archive_queue_results(queue):
    finish = queue.task_done

    @wraps(finish)
    def record(item_id, history_result, status, process_item=None):
        item = None
        try:
            with queue.mutex:
                item = queue.currently_running.get(item_id)
        except Exception:
            item = None
        if status and status.status_str == "error":
            try:
                if item is not None:
                    save_failure(item, status.messages)
            except Exception:
                logging.exception("Could not save the mobile studio failure record")
        else:
            try:
                save_completed_result(item, history_result, status)
            except Exception:
                logging.exception("Could not archive the mobile studio result")
        return finish(item_id, history_result, status, process_item)

    queue.task_done = record


def sync_history_into_results(queue):
    history = queue.get_history()
    if not history:
        return
    with closing(results_db()) as db:
        known = {row[0] for row in db.execute("SELECT id FROM results")}
    for prompt_id, history_item in history.items():
        if prompt_id in known:
            continue
        try:
            row = _job_row_from_history(prompt_id, history_item)
            if row:
                upsert_result(row)
        except Exception:
            logging.exception("Could not sync history item %s", prompt_id)


def _decode_json(raw, fallback):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def row_to_job(row):
    preview = _decode_json(row["preview_json"], None)
    outputs = _decode_json(row["outputs_json"], [])
    error = _decode_json(row["error_json"], None)
    return {
        "id": row["id"],
        "status": row["status"],
        "title": row["title"] or "ComfyUI 작업",
        "brief": row["brief"] or "",
        "create_time": row["create_time"],
        "execution_end_time": row["ended"],
        "outputs_count": row["outputs_count"] or 0,
        "preview_output": preview,
        "archived_outputs": outputs,
        "execution_error": error,
        "persisted": True,
    }


def query_recent_results(days, limit, offset=0):
    days = days if days in ALLOWED_DAYS else 3
    limit = max(1, min(int(limit), 200))
    offset = max(0, int(offset))
    since = int(time.time() * 1000) - days * DAY_MS
    with closing(results_db()) as db:
        db.row_factory = sqlite3.Row
        total = db.execute(
            "SELECT COUNT(*) FROM results WHERE ended >= ? AND status IN ('completed','failed')",
            (since,),
        ).fetchone()[0]
        rows = db.execute(
            """SELECT * FROM results
               WHERE ended >= ? AND status IN ('completed','failed')
               ORDER BY ended DESC, id DESC
               LIMIT ? OFFSET ?""",
            (since, limit, offset),
        ).fetchall()
    jobs = [row_to_job(row) for row in rows]
    return {
        "days": days,
        "jobs": jobs,
        "pagination": {
            "offset": offset,
            "limit": limit,
            "total": total,
            "has_more": offset + len(jobs) < total,
        },
    }


def recent_failures(limit):
    with closing(failure_db()) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM failures ORDER BY ended DESC, id DESC LIMIT ?", (limit + 1,)).fetchall()
    return {"jobs": [dict(r) for r in rows[:limit]], "more": len(rows) > limit}


def register_queue(routes, server):
    archive_queue_results(server.prompt_queue)

    @routes.get("/mobile/failures")
    async def failures(request):
        try:
            limit = max(1, int(request.query.get("limit", 3)))
        except (ValueError, OverflowError):
            raise web.HTTPBadRequest()
        result = await asyncio.to_thread(recent_failures, min(limit, 2**31 - 1))
        return web.json_response(result, headers={"Cache-Control": "no-store"})

    @routes.get("/mobile/recent-results")
    async def recent_results(request):
        try:
            days = int(request.query.get("days", 3))
            limit = int(request.query.get("limit", 24))
            offset = int(request.query.get("offset", 0))
        except (ValueError, OverflowError):
            raise web.HTTPBadRequest()
        if days not in ALLOWED_DAYS:
            raise web.HTTPBadRequest(text="days must be 3, 7, or 30")

        def load():
            sync_history_into_results(server.prompt_queue)
            return query_recent_results(days, limit, offset)

        result = await asyncio.to_thread(load)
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
