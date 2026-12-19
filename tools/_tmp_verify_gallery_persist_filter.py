"""Smoke: recent-results day filter + studio UI markers + DB persist helpers."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "gallery_persist_filter_20261204"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8188"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "custom_nodes" / "comfyui-phone-studio"))


def get(path, timeout=20):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return r.read(), r.status, r.headers.get("Content-Type", "")


def get_json(path, timeout=20):
    body, status, _ = get(path, timeout=timeout)
    return json.loads(body.decode("utf-8")), status


def main():
    checks = {}
    # --- offline DB unit ---
    import folder_paths
    import phone_queue as pq

    with tempfile.TemporaryDirectory() as tmp:
        folder_paths.get_user_directory = lambda: tmp  # type: ignore
        now = int(time.time() * 1000)
        pq.upsert_result({
            "id": "11111111-1111-1111-1111-111111111111",
            "status": "completed",
            "title": "Krea 2 이미지 생성",
            "brief": "desk",
            "create_time": now - 2 * pq.DAY_MS,
            "ended": now - 2 * pq.DAY_MS,
            "outputs_count": 1,
            "preview_json": json.dumps({"filename": "a.png", "subfolder": "", "type": "output"}),
            "outputs_json": json.dumps([{"filename": "a.png", "subfolder": "", "type": "output"}]),
            "error_json": None,
        })
        pq.upsert_result({
            "id": "22222222-2222-2222-2222-222222222222",
            "status": "failed",
            "title": "H3 영상 생성",
            "brief": "",
            "create_time": now - 5 * pq.DAY_MS,
            "ended": now - 5 * pq.DAY_MS,
            "outputs_count": 0,
            "preview_json": None,
            "outputs_json": "[]",
            "error_json": json.dumps({"exception_message": "boom"}),
        })
        pq.upsert_result({
            "id": "33333333-3333-3333-3333-333333333333",
            "status": "completed",
            "title": "old",
            "brief": "",
            "create_time": now - 40 * pq.DAY_MS,
            "ended": now - 40 * pq.DAY_MS,
            "outputs_count": 1,
            "preview_json": json.dumps({"filename": "old.png", "subfolder": "", "type": "output"}),
            "outputs_json": "[]",
            "error_json": None,
        })
        d3 = pq.query_recent_results(3, 50, 0)
        d7 = pq.query_recent_results(7, 50, 0)
        d30 = pq.query_recent_results(30, 50, 0)
        checks["db_default_3_days"] = [j["id"] for j in d3["jobs"]] == ["11111111-1111-1111-1111-111111111111"]
        checks["db_7_days_includes_fail"] = {j["id"] for j in d7["jobs"]} == {
            "11111111-1111-1111-1111-111111111111",
            "22222222-2222-2222-2222-222222222222",
        }
        checks["db_30_excludes_retention_prune"] = "33333333-3333-3333-3333-333333333333" not in {
            j["id"] for j in d30["jobs"]
        } and d30["pagination"]["total"] >= 2
        checks["db_persisted_flag"] = all(j.get("persisted") for j in d3["jobs"])

    # --- served studio assets (no Comfy restart needed for FileResponse) ---
    try:
        js, js_status, _ = get("/mobile/studio.mjs")
        css, css_status, _ = get("/mobile/studio.css")
        text = js.decode("utf-8", "replace")
        style = css.decode("utf-8", "replace")
        checks["served_js"] = js_status == 200
        checks["served_css"] = css_status == 200
        checks["ui_day_options"] = all(x in text for x in ["frame-phone-recent-days", "RECENT_DAY_OPTIONS", "['3','3일']", "['7','7일']", "['30','1달']"])
        checks["ui_default_3"] = "return '3'" in text and "recentDays()" in text
        checks["ui_endpoint"] = "/mobile/recent-results?" in text
        checks["ui_gallery_prev_next"] = "prevLabel='이전'" in text and "gallery:true" in text and "resultTitleRow('최근 결과'" in text
        checks["ui_archive_fallback"] = "archivedJobMedia" in text and "보관된 미리보기" in text
        checks["css_recent_days"] = ".recent-days" in style
    except Exception as err:
        checks["served_assets_error"] = str(err)

    # --- live endpoint (needs custom node reload) ---
    endpoint_ok = False
    endpoint_detail = None
    try:
        page, status = get_json("/mobile/recent-results?days=3&limit=12&offset=0")
        endpoint_ok = status == 200 and page.get("days") == 3 and "jobs" in page and "pagination" in page
        endpoint_detail = {"status": status, "days": page.get("days"), "total": page.get("pagination", {}).get("total"), "count": len(page.get("jobs") or [])}
        for days in (3, 7, 30):
            p, st = get_json(f"/mobile/recent-results?days={days}&limit=5")
            checks[f"live_days_{days}"] = st == 200 and p.get("days") == days
        bad_status = None
        try:
            get_json("/mobile/recent-results?days=5")
        except urllib.error.HTTPError as err:
            bad_status = err.code
        checks["live_rejects_bad_days"] = bad_status == 400
    except urllib.error.HTTPError as err:
        endpoint_detail = {"http_error": err.code, "body": err.read().decode("utf-8", "replace")[:300]}
        checks["live_endpoint_loaded"] = False
    except Exception as err:
        endpoint_detail = {"error": str(err)}
        checks["live_endpoint_loaded"] = False
    else:
        checks["live_endpoint_loaded"] = endpoint_ok

    payload = {
        "ok": all(v is True for k, v in checks.items() if k != "served_assets_error"),
        "checks": checks,
        "endpoint": endpoint_detail,
    }
    # Treat missing live endpoint as not fully ok
    if not checks.get("live_endpoint_loaded"):
        payload["ok"] = False
        payload["needs_comfy_reload"] = True
    (OUT / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
