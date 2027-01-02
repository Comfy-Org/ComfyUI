#!/usr/bin/env python3
"""E2E: phone-studio edit tab Krea2 / Qwen 2.1 / MiniMax H3."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "phone_studio_edit_engines_20261202"
BASE = "http://100.85.179.0:8188"


def req(path, method="GET", body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(BASE.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            if "json" in ctype or path.startswith("/mobile/config") or path.startswith("/object_info") or path == "/prompt":
                return json.loads(raw.decode("utf-8", "replace")), resp.status
            return raw.decode("utf-8", "replace"), resp.status
    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8", "replace")
        try:
            return json.loads(raw), error.code
        except Exception:
            return raw, error.code


def upload_png(path: Path) -> str:
    boundary = "----phoneeditengines"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{path.name}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        BASE.rstrip("/") + "/upload/image",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as resp:
        return json.loads(resp.read().decode())["name"]


def wait_job(prompt_id: str, timeout: float = 900) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body, status = req(f"/api/jobs/{prompt_id}", timeout=30)
        if status == 404:
            time.sleep(1.5)
            continue
        if status != 200:
            raise SystemExit(f"job poll failed {status} {body}")
        if body.get("status") in {"completed", "failed", "cancelled"}:
            return body
        time.sleep(2)
    raise SystemExit(f"timeout {prompt_id}")


def saved_images(job: dict, node_id: str) -> list[str]:
    out = []
    for files in (job.get("outputs") or {}).get(node_id, {}).values():
        if isinstance(files, list):
            for item in files:
                if isinstance(item, dict) and item.get("filename"):
                    out.append(item["filename"])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    evidence = []

    js, status = req("/mobile/studio.mjs")
    markers = {
        "edit_engines": "EDIT_ENGINES" in js and "edit_qwen" in js and "edit_h3" in js,
        "toggle": "editEngineToggle" in js and "Qwen 2.1" in js,
        "graph_qwen": "eng==='qwen'" in js,
        "graph_h3": "eng==='h3'" in js,
    }
    evidence.append({"check": "studio_js", "status": status, **markers})
    if status != 200 or not all(markers.values()):
        raise SystemExit(f"studio markers failed: {markers}")

    for key in ("edit", "edit_qwen", "edit_h3"):
        cfg, status = req(f"/mobile/config/{key}")
        evidence.append({"check": f"config_{key}", "status": status, "name": cfg.get("name") if isinstance(cfg, dict) else None, "nodes": len((cfg or {}).get("graph") or {})})
        if status != 200 or "graph" not in cfg:
            raise SystemExit(f"config {key} failed: {status} {cfg}")

    src = OUT / "edit_engines_source_9x16.png"
    Image.new("RGB", (576, 1024), (48, 110, 170)).save(src)
    uploaded = upload_png(src)
    evidence.append({"check": "upload", "name": uploaded})
    prompt = "Change her outfit to a red raincoat. Preserve the exact facial identity."

    runs = []

    # Krea2 — 1 step smoke (LoRA required)
    cfg, _ = req("/mobile/config/edit")
    g = json.loads(json.dumps(cfg["graph"]))
    n = lambda i: g[str(i)]["inputs"]
    n(4)["lora_name"] = "krea2_identity_edit_v1_2_r128.safetensors"
    n(4)["strength_model"] = 1.0
    n(5)["image"] = uploaded
    n(9).update({"aspect_ratio": "9:16 (Portrait Widescreen)", "megapixels": 0.5})
    n(10).update({"prompt": prompt, "grounding_px": 768})
    n(11).update({"prompt": "", "grounding_px": 768})
    n(12).update({"seed": 11, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0})
    runs.append(("krea2", g, "14", {"phone_studio_edit_engine": "krea2"}))

    # Qwen — 2 steps
    cfg, _ = req("/mobile/config/edit_qwen")
    g = json.loads(json.dumps(cfg["graph"]))
    n = lambda i: g[str(i)]["inputs"]
    n(4)["image"] = uploaded
    n(5).update({"prompt": prompt, "negative_prompt": "", "resolution": 0})
    n(5)["images.image_1"] = ["4", 0]
    n(6).update({"seed": 13, "steps": 2, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0})
    runs.append(("qwen", g, "8", {"phone_studio_edit_engine": "qwen"}))

    # H3 — 2 steps
    cfg, _ = req("/mobile/config/edit_h3")
    g = json.loads(json.dumps(cfg["graph"]))
    n = lambda i: g[str(i)]["inputs"]
    n(4)["image"] = uploaded
    n(5).update({"prompt": prompt, "width": 0, "height": 0})
    n(5)["images.image_1"] = ["4", 0]
    n(2)["device"] = "cpu"
    n(7).update({"seed": 17, "steps": 2, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0})
    runs.append(("h3", g, "9", {"phone_studio_edit_engine": "h3"}))

    for name, graph, save_id, extra in runs:
        req("/mobile/prepare-vram", "POST", {})
        body, status = req(
            "/prompt",
            "POST",
            {
                "prompt": graph,
                "client_id": f"e2e-edit-{name}",
                "extra_data": {"phone_studio_brief": f"edit-{name}", **extra},
                "partial_execution_targets": [save_id],
            },
            timeout=60,
        )
        evidence.append({"check": f"queue_{name}", "status": status, "body": str(body)[:220]})
        if status != 200:
            raise SystemExit(f"queue {name} failed: {status} {body}")
        prompt_id = body["prompt_id"]
        job = wait_job(prompt_id, timeout=900)
        files = saved_images(job, save_id)
        evidence.append(
            {
                "check": f"job_{name}",
                "prompt_id": prompt_id,
                "status": job.get("status"),
                "error": (job.get("execution_error") or {}).get("exception_message"),
                "files": files,
            }
        )
        if job.get("status") != "completed" or not files:
            raise SystemExit(f"{name} failed: {job.get('status')} {evidence[-1]['error']}")

    result = {"ok": True, "base": BASE, "evidence": evidence}
    (OUT / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(OUT / "result.json"), "engines": [r[0] for r in runs]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
