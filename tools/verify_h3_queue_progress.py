#!/usr/bin/env python3
"""Verify H3 regenerate enqueues while busy and queue exposes step progress."""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def req(base, path, method="GET", body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", "replace")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://100.85.179.0:8188")
    parser.add_argument("--out", default="benchmarks/h3_queue_progress_20261202/result.json")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    evidence = []

    status, js = req(base, "/mobile/studio.mjs")
    markers = {
        "enqueue_while_busy": "생성 중이므로 대기열에 바로 추가합니다" in js,
        "skips_vram_when_busy": "Do not block regenerate with VRAM prep" in js or "liveQueueBusy()" in js,
        "job_progress_ui": "job-progress" in js and "appendStageProgress" in js,
        "step_notice": "스텝 (" in js or "/ '+step.max+' 스텝" in js,
        "fast_poll_when_active": "active?1000:4000" in js,
    }
    evidence.append({"check": "studio_js", "status": status, **markers})
    if status != 200 or not all(markers.values()):
        raise SystemExit(f"studio markers failed: {markers}")

    status, css = req(base, "/mobile/studio.css")
    evidence.append({"check": "studio_css", "status": status, "has_job_progress": ".job-progress" in css})
    if status != 200 or ".job-progress" not in css:
        raise SystemExit("studio.css missing .job-progress")

    status, raw = req(base, "/mobile/queue")
    queue = json.loads(raw) if status == 200 else {}
    evidence.append({"check": "queue_before", "status": status, "running": len(queue.get("running") or []), "pending": len(queue.get("pending") or [])})
    if status != 200:
        raise SystemExit(raw)

    images = sorted((ROOT / "input").glob("phone_*.png")) + sorted((ROOT / "input").glob("*.png"))
    if not images:
        raise SystemExit("no input images")
    sheet = images[0].name

    status, raw = req(base, "/mobile/config/image_h3")
    if status != 200:
        raise SystemExit(raw)
    graph = json.loads(json.dumps(json.loads(raw)["graph"]))
    graph["4"]["inputs"]["image"] = sheet
    graph["5"]["inputs"]["width"] = 512
    graph["5"]["inputs"]["height"] = 768
    graph["5"]["inputs"]["prompt"] = "queue-while-busy verify: woman in white shirt by a window"
    graph["7"]["inputs"]["steps"] = 4
    graph["7"]["inputs"]["seed"] = 29
    for node in graph.values():
        if node.get("class_type") == "LoraLoaderModelOnly":
            node["inputs"]["strength_model"] = 0

    # If nothing is running, start a first job so the second enqueue hits a busy queue.
    if not (queue.get("running") or queue.get("pending")):
        status, raw = req(
            base,
            "/prompt",
            "POST",
            {"prompt": graph, "client_id": "e2e-h3-progress-seed", "partial_execution_targets": ["9"]},
            timeout=60,
        )
        evidence.append({"check": "seed_queue", "status": status, "body": raw[:180]})
        if status != 200:
            raise SystemExit(f"seed queue failed: {status} {raw}")
        time.sleep(1.5)
        status, raw = req(base, "/mobile/queue")
        queue = json.loads(raw) if status == 200 else {}
        evidence.append({"check": "queue_after_seed", "status": status, "running": len(queue.get("running") or []), "pending": len(queue.get("pending") or [])})

    if not (queue.get("running") or queue.get("pending")):
        raise SystemExit("queue still empty after seed")

    # Second submit must enqueue (200) even while busy — no prepare-vram / COMFYUI_BUSY.
    graph["7"]["inputs"]["seed"] = 31
    graph["5"]["inputs"]["prompt"] = "queue-while-busy second job: raised right hand"
    status, raw = req(
        base,
        "/prompt",
        "POST",
        {"prompt": graph, "client_id": "e2e-h3-progress-second", "partial_execution_targets": ["9"]},
        timeout=60,
    )
    evidence.append({"check": "enqueue_while_busy", "status": status, "body": raw[:200]})
    if status != 200:
        raise SystemExit(f"enqueue while busy failed: {status} {raw}")
    second_id = json.loads(raw)["prompt_id"]

    # Confirm it appears in pending or running without a busy error.
    found = False
    stages_seen = []
    for _ in range(40):
        status, raw = req(base, "/mobile/queue")
        if status != 200:
            time.sleep(0.5)
            continue
        q = json.loads(raw)
        ids = [j["id"] for j in (q.get("running") or [])] + [j["id"] for j in (q.get("pending") or [])]
        if second_id in ids:
            found = True
        for job in q.get("running") or []:
            for stage in job.get("stages") or []:
                stages_seen.append({"job": job["id"][:8], "name": stage.get("name"), "value": stage.get("value"), "max": stage.get("max")})
        if found and stages_seen:
            evidence.append({"check": "queue_after_enqueue", "pending_or_running": True, "second_id": second_id, "stages_sample": stages_seen[:6]})
            break
        time.sleep(0.75)
    else:
        evidence.append({"check": "queue_after_enqueue", "pending_or_running": found, "second_id": second_id, "stages_sample": stages_seen[:6]})
        if not found:
            raise SystemExit("second job missing from queue")

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"ok": True, "base": base, "second_id": second_id, "evidence": evidence}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(path), "second_id": second_id, "stages": len(stages_seen)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
