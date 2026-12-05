#!/usr/bin/env python3
"""Verify /mobile H3 Gemma write works while Comfy queue is busy."""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def req(base: str, path: str, method="GET", body=None, timeout=120):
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
    parser.add_argument("--out", default="benchmarks/h3_gemma_busy_write_20261202/result.json")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    evidence = []

    status, raw = req(base, "/mobile/health")
    evidence.append({"check": "health", "status": status, "body": raw[:120]})
    if status != 200 or '"ok"' not in raw:
        raise SystemExit(f"health failed: {status} {raw}")

    status, raw = req(base, "/mobile/prepare-vram", "POST", {})
    evidence.append({"check": "prepare_idle", "status": status, "body": raw[:200]})
    if status != 200:
        raise SystemExit(f"prepare idle failed: {status} {raw}")

    images = sorted((ROOT / "input").glob("phone_*.png")) + sorted((ROOT / "input").glob("*.png"))
    if not images:
        raise SystemExit("no input images for H3 queue fixture")
    sheet = images[0].name

    status, raw = req(base, "/mobile/config/image_h3")
    if status != 200:
        raise SystemExit(f"config failed: {status} {raw}")
    graph = json.loads(raw)["graph"]
    graph = json.loads(json.dumps(graph))
    graph["4"]["inputs"]["image"] = sheet
    graph["5"]["inputs"]["prompt"] = "a woman raises her right hand by a window"
    graph["5"]["inputs"]["width"] = 512
    graph["5"]["inputs"]["height"] = 768
    graph["7"]["inputs"]["steps"] = 20
    graph["7"]["inputs"]["seed"] = 1
    for node in graph.values():
        if node.get("class_type") == "LoraLoaderModelOnly":
            node["inputs"]["strength_model"] = 0

    status, raw = req(
        base,
        "/prompt",
        "POST",
        {"prompt": graph, "client_id": "e2e-busy-gemma", "partial_execution_targets": ["9"]},
        timeout=60,
    )
    evidence.append({"check": "queue_h3", "status": status, "body": raw[:200]})
    if status != 200:
        raise SystemExit(f"queue failed: {status} {raw}")
    prompt_id = json.loads(raw)["prompt_id"]

    busy = False
    for _ in range(40):
        status, raw = req(base, "/queue")
        queue = json.loads(raw)
        if queue.get("queue_running") or queue.get("queue_pending"):
            busy = True
            break
        time.sleep(0.5)
    evidence.append({"check": "queue_busy", "busy": busy, "prompt_id": prompt_id})
    if not busy:
        raise SystemExit("queue never became busy")

    status, raw = req(base, "/mobile/prepare-vram", "POST", {})
    evidence.append({"check": "prepare_busy", "status": status, "body": raw[:240]})
    if status != 409 or "COMFYUI_BUSY" not in raw:
        raise SystemExit(f"prepare busy expected 409 COMFYUI_BUSY: {status} {raw}")

    status, raw = req(
        base,
        "/mobile/h3-image-prompt",
        "POST",
        {"prompt": "흰 셔츠를 입은 여자가 창가에서 오른손을 든다.", "writing_style": "faithful", "sheet": True},
        timeout=600,
    )
    evidence.append({"check": "write_while_busy", "status": status, "body": raw[:320]})
    if status != 200 or "positive_prompt" not in raw:
        raise SystemExit(f"write while busy failed: {status} {raw}")
    payload = json.loads(raw)
    if payload.get("n_gpu_layers") != 0:
        raise SystemExit(f"expected n_gpu_layers=0, got {payload.get('n_gpu_layers')}")

    status, js = req(base, "/mobile/studio.mjs")
    evidence.append({
        "check": "studio_js",
        "status": status,
        "has_comfyQueueBusy": "comfyQueueBusy" in js,
        "preserves_offline_message": "err.message||" in js,
        "parses_body_code": "body?.code" in js or "body.code" in js,
    })
    if status != 200 or "comfyQueueBusy" not in js:
        raise SystemExit("studio.mjs missing comfyQueueBusy helper")

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "ok": True,
        "base": base,
        "evidence": evidence,
        "prompt": payload.get("positive_prompt"),
        "n_gpu_layers": payload.get("n_gpu_layers"),
    }
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "ok": True,
        "out": str(out),
        "prepare_busy": 409,
        "write_while_busy": 200,
        "prompt_len": len(payload.get("positive_prompt") or ""),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
