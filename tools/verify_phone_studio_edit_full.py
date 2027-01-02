"""Run only Full Identity Edit KSampler path; require SaveImage success."""
from __future__ import annotations

import json
import sys
import time
import uuid
from io import BytesIO
from pathlib import Path
from urllib import error, parse, request

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8188"
OUT = ROOT / "benchmarks" / "phone_studio_edit_full"
WANT_LORA = "krea2_identity_edit_v1_2_r128.safetensors"


def get(path: str, timeout: float = 60):
    with request.urlopen(BASE + path, timeout=timeout) as resp:
        data = resp.read()
        if not data:
            return {}, resp.status
        ctype = resp.headers.get("Content-Type", "")
        if "json" in (ctype or "").lower() or path.startswith(("/object_info", "/history", "/mobile/", "/queue", "/system")):
            return json.loads(data), resp.status
        return data, resp.status


def post_json(path: str, body: dict | None = None, timeout: float = 120):
    raw = b"{}" if body is None else json.dumps(body).encode("utf-8")
    req = request.Request(BASE + path, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            return (json.loads(data) if data else None), resp.status, None
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail) if detail else {}
        except Exception:
            pass
        return detail, exc.code, str(exc)


def upload_png(path: Path) -> str:
    boundary = "----EditFull" + uuid.uuid4().hex
    body = BytesIO()
    payload = path.read_bytes()
    body.write(f"--{boundary}\r\n".encode())
    body.write(f'Content-Disposition: form-data; name="image"; filename="{path.name}"\r\n'.encode())
    body.write(b"Content-Type: image/png\r\n\r\n")
    body.write(payload)
    body.write(f"\r\n--{boundary}--\r\n".encode())
    req = request.Request(
        BASE + "/upload/image",
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())["name"]


def closest_ratio(w: int, h: int, options: list[str]) -> str:
    target = w / max(1, h)
    best, score = options[0], 1e9
    for item in options:
        a, b = map(int, item.split(" ")[0].split(":"))
        diff = abs(a / b - target)
        if diff < score:
            best, score = item, diff
    return best


def combo_options(spec):
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return spec[0]
    if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options") or []
    if isinstance(spec, dict):
        return spec.get("options") or []
    return []


def wait_history(prompt_id: str, timeout: float = 600) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            hist, status = get(f"/history/{prompt_id}", timeout=30)
        except Exception:
            time.sleep(2)
            continue
        if status == 200 and isinstance(hist, dict) and prompt_id in hist:
            return hist[prompt_id]
        time.sleep(2)
    raise TimeoutError(prompt_id)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"base": BASE}

    health, _ = get("/mobile/health")
    report["health"] = health
    cfg, _ = get("/mobile/config/edit")
    info, _ = get("/object_info/ResolutionSelector")
    ratios = combo_options(info["ResolutionSelector"]["input"]["required"]["aspect_ratio"])
    src = OUT / "edit_full_source_9x16.png"
    Image.new("RGB", (720, 1280), (30, 80, 140)).save(src)
    uploaded = upload_png(src)
    aspect = closest_ratio(720, 1280, ratios)
    g = json.loads(json.dumps(cfg["graph"]))
    n = lambda i: g[str(i)]["inputs"]
    n(4).update({"lora_name": WANT_LORA, "strength_model": 1.0})
    n(5)["image"] = uploaded
    n(9).update({"aspect_ratio": aspect, "megapixels": 0.5})
    n(10).update({"prompt": "Keep identity. Soft daylight. No text overlays.", "grounding_px": 768})
    n(11).update({"prompt": "", "grounding_px": 768})
    n(12).update({"seed": 42, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0})
    body = {
        "prompt": g,
        "client_id": str(uuid.uuid4()),
        "extra_data": {"phone_studio_brief": "edit-full-only"},
        "partial_execution_targets": ["14"],
    }
    resp, status, err = post_json("/prompt", body)
    report["submit"] = {"status": status, "resp": resp, "err": err, "aspect": aspect, "image": uploaded}
    if status != 200 or not isinstance(resp, dict) or "prompt_id" not in resp:
        (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("FAIL submit", report["submit"])
        return 1
    prompt_id = resp["prompt_id"]
    hist = wait_history(prompt_id, timeout=600)
    st = hist.get("status") or {}
    outs = hist.get("outputs") or {}
    err_msgs = [m for m in (st.get("messages") or []) if m and m[0] == "execution_error"]
    images = []
    for node_out in outs.values():
        images.extend(node_out.get("images") or [])
    ok = (st.get("completed") is True or st.get("status_str") == "success") and not err_msgs and bool(images)
    report["history"] = {
        "prompt_id": prompt_id,
        "status_str": st.get("status_str"),
        "completed": st.get("completed"),
        "errors": err_msgs[:1],
        "images": images,
        "output_nodes": list(outs),
    }
    report["pass"] = ok
    # capture process memory snapshot
    try:
        stats, _ = get("/system_stats")
        report["system_stats"] = {
            "ram_free": stats.get("system", {}).get("ram_free"),
            "vram_free": (stats.get("devices") or [{}])[0].get("vram_free"),
            "argv": stats.get("system", {}).get("argv"),
        }
    except Exception as exc:
        report["system_stats_error"] = str(exc)
    (OUT / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PASS" if ok else "FAIL", json.dumps(report["history"], ensure_ascii=False)[:800])
    print("WROTE", OUT / "result.json")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
