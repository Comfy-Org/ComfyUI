#!/usr/bin/env python3
"""E2E: H3 image queue attaches Gemma4 writer that runs when the turn arrives."""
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


def wait_job(base, prompt_id, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status, raw = req(base, f"/api/jobs/{prompt_id}", timeout=30)
        if status == 404:
            time.sleep(1)
            continue
        if status != 200:
            raise SystemExit(f"job poll failed: {status} {raw[:200]}")
        job = json.loads(raw)
        if job.get("status") in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(2)
    raise SystemExit("job timeout")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://100.85.179.0:8188")
    parser.add_argument("--out", default="benchmarks/h3_queued_gemma_image_20261202/result.json")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    evidence = []

    status, raw = req(base, "/mobile/health")
    evidence.append({"check": "health", "status": status, "body": raw[:120]})
    if status != 200:
        raise SystemExit(raw)

    status, raw = req(base, "/object_info/H3QueuedImagePromptWriter")
    evidence.append({"check": "node_registered", "status": status, "body": raw[:240]})
    if status != 200 or "H3QueuedImagePromptWriter" not in raw:
        raise SystemExit(f"queued image writer missing: {status} {raw[:200]}")

    status, js = req(base, "/mobile/studio.mjs")
    markers = {
        "has_h3_local_gemma_checkbox": "Gemma4로 프롬프트 작성 후 생성" in js,
        "no_writer_roundtrip_gate": "Writer 탭에서 Gemma4 · 정지 이미지를 선택하세요" not in js,
        "has_attach_from_h3_tab": "imageH3PictureNotes" in js and "attachQueuedImageWriter" in js,
        "has_iphone_flash": "iphone_flash" in js,
        "uses_h3_attachments": "첨부 참조:" in js,
    }
    evidence.append({"check": "studio_js", "status": status, **markers})
    if status != 200 or not all(markers.values()):
        raise SystemExit(f"studio markers failed: {markers}")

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
    graph["7"]["inputs"]["steps"] = 4
    graph["7"]["inputs"]["seed"] = 7
    for node in graph.values():
        if node.get("class_type") == "LoraLoaderModelOnly":
            node["inputs"]["strength_model"] = 0

    # Mirror H3-tab attachQueuedImageWriter: scene text + local attachment notes only.
    brief = (
        "흰 셔츠를 입은 여자가 창가에서 오른손을 살짝 든다. 배경은 밝은 거실.\n"
        "첨부 참조:\n"
        f"<Picture 1> = 캐릭터 시트 · {sheet}"
    )
    evidence.append({"check": "h3_tab_attachments", "brief_has_notes": "첨부 참조:" in brief, "sheet": sheet})
    graph["90"] = {"class_type": "PrimitiveStringMultiline", "inputs": {"value": brief}, "_meta": {"title": "장면 설명"}}
    graph["91"] = {
        "class_type": "H3QueuedImagePromptWriter",
        "inputs": {
            "brief": ["90", 0],
            "writing_style": "faithful",
            "preset": "sheet",
            "sheet": True,
            "auto_vram": True,
        },
        "_meta": {"title": "Gemma4 · 예약 이미지 프롬프트"},
    }
    graph["5"]["inputs"]["prompt"] = ["91", 0]

    status, raw = req(base, "/mobile/prepare-vram", "POST", {})
    evidence.append({"check": "prepare_before", "status": status, "body": raw[:120]})

    status, raw = req(
        base,
        "/prompt",
        "POST",
        {"prompt": graph, "client_id": "e2e-queued-gemma-image", "partial_execution_targets": ["9"]},
        timeout=60,
    )
    evidence.append({"check": "queue", "status": status, "body": raw[:200]})
    if status != 200:
        raise SystemExit(f"queue failed: {status} {raw}")
    prompt_id = json.loads(raw)["prompt_id"]
    job = wait_job(base, prompt_id, timeout=900)
    evidence.append({
        "check": "job",
        "status": job.get("status"),
        "error": (job.get("execution_error") or {}).get("exception_message"),
        "outputs": list((job.get("outputs") or {}).keys()),
    })
    if job.get("status") != "completed":
        raise SystemExit(f"job failed: {job.get('status')} {evidence[-1]['error']}")

    writer_text = None
    out = job.get("outputs") or {}
    if "91" in out and isinstance(out["91"].get("text"), list):
        writer_text = "\n".join(t for t in out["91"]["text"] if isinstance(t, str)).strip()
    evidence.append({"check": "writer_text", "prompt": writer_text, "len": len(writer_text or "")})
    if not writer_text or "woman" not in writer_text.lower():
        raise SystemExit(f"unexpected writer text: {writer_text!r}")

    images_out = []
    for files in (out.get("9") or {}).values():
        if isinstance(files, list):
            for item in files:
                if isinstance(item, dict) and item.get("filename"):
                    images_out.append(item["filename"])
    evidence.append({"check": "saved_images", "files": images_out})
    if not images_out:
        raise SystemExit("no saved image")

    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"ok": True, "base": base, "prompt_id": prompt_id, "evidence": evidence, "writer_text": writer_text}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(path), "prompt_id": prompt_id, "writer_len": len(writer_text)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
