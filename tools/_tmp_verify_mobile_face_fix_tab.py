"""Smoke: mobile Face Fix (기타 툴) config + track path with video + face/sheet refs."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "mobile_face_fix_tab_20261204"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8188"
VIDEO = "facefix_smoke_clip.mp4"
FACE = "facefix_smoke_face.png"
EXTRA = "krea_sheet_comparison_face.png"


def get_json(path, timeout=60):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.status


def post_json(path, payload, timeout=60):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.status


def wait_job(prompt_id, timeout=180):
    started = time.time()
    while time.time() - started < timeout:
        try:
            job, _ = get_json(f"/api/jobs/{prompt_id}", timeout=15)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                time.sleep(0.8)
                continue
            raise
        status = job.get("status")
        if status in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.8)
    raise TimeoutError(f"job {prompt_id} timed out")


def build_graph(template):
    g = json.loads(json.dumps(template["graph"]))
    g["260"]["inputs"]["video"] = VIDEO
    g["260"]["inputs"]["frame_load_cap"] = 8
    g["257"]["inputs"]["image"] = FACE
    g["163"]["inputs"]["identity_reference"] = ["257", 0]
    g["163"]["inputs"]["select"] = "largest_face"
    g["163"]["inputs"]["select_index"] = 0
    g["163"]["inputs"]["identity_track"] = True
    # Extra face/sheet → ref_image_1 (same resize chain as graphFor tools)
    g["501"] = {"class_type": "LoadImage", "inputs": {"image": EXTRA}, "_meta": {"title": "Face ref 2"}}
    g["521"] = {
        "class_type": "ResizeImageMaskNode",
        "inputs": {
            "input": ["501", 0],
            "resize_type": "scale total pixels",
            "resize_type.megapixels": 2,
            "scale_method": "area",
        },
        "_meta": {"title": "Face resize A 2"},
    }
    g["541"] = {
        "class_type": "ResizeImageMaskNode",
        "inputs": {
            "input": ["521", 0],
            "resize_type": "scale to multiple",
            "resize_type.multiple": 32,
            "scale_method": "area",
        },
        "_meta": {"title": "Face resize B 2"},
    }
    g["164"]["inputs"]["ref_images.ref_image_1"] = ["541", 0]
    # Lightweight SaveImage on track crops for smoke (not full H3 redraw).
    g["900"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["163", 0], "filename_prefix": "mobile_facefix_tab_crop"},
        "_meta": {"title": "Face Fix tab smoke crops"},
    }
    return g


def main():
    report = {"ok": False, "checks": {}, "errors": []}
    studio = ROOT / "custom_nodes" / "comfyui-phone-studio" / "studio.mjs"
    text = studio.read_text(encoding="utf-8")
    report["checks"]["studio_has_tools_mode"] = "tools:['기타 툴'" in text or 'tools:["기타 툴"' in text or "tools:['기타 툴'" in text
    report["checks"]["studio_has_face_fix_config"] = "face_fix" in text and "toolsConfigKey" in text
    report["checks"]["studio_graph_identity_ref"] = "identity_reference" in text and "filledToolsExtraRefs" in text
    report["checks"]["template_exists"] = (ROOT / "custom_nodes/comfyui-phone-studio/templates/face_fix.json").is_file()
    report["checks"]["video_fixture"] = (ROOT / "input" / VIDEO).is_file()
    report["checks"]["face_fixture"] = (ROOT / "input" / FACE).is_file()
    report["checks"]["extra_fixture"] = (ROOT / "input" / EXTRA).is_file()

    try:
        cfg, status = get_json("/mobile/config/face_fix", timeout=30)
        report["checks"]["config_http"] = status == 200
        report["checks"]["config_has_track"] = "163" in (cfg.get("graph") or {})
        report["checks"]["config_has_video"] = (cfg.get("graph") or {}).get("260", {}).get("class_type") == "VHS_LoadVideo"
        report["checks"]["config_has_face"] = (cfg.get("graph") or {}).get("257", {}).get("class_type") == "LoadImage"
        report["config_name"] = cfg.get("name")
    except Exception as err:
        report["checks"]["config_http"] = False
        report["errors"].append(f"config: {err}")
        OUT.joinpath("result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(1)

    try:
        health, _ = get_json("/mobile/health", timeout=10)
        report["checks"]["mobile_health"] = health.get("ok") is True
    except Exception as err:
        report["checks"]["mobile_health"] = False
        report["errors"].append(f"health: {err}")

    graph = build_graph(cfg)
    (OUT / "smoke_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        queued, _ = post_json(
            "/prompt",
            {
                "prompt": graph,
                "client_id": str(uuid.uuid4()),
                "partial_execution_targets": ["900"],
                "extra_data": {"phone_studio_brief": "mobile face fix tab smoke"},
            },
            timeout=60,
        )
        prompt_id = queued.get("prompt_id")
        report["prompt_id"] = prompt_id
        report["checks"]["prompt_accepted"] = bool(prompt_id)
        if queued.get("node_errors"):
            report["node_errors"] = queued["node_errors"]
            report["errors"].append("node_errors on queue")
        job = wait_job(prompt_id, timeout=240)
        report["job_status"] = job.get("status")
        report["checks"]["job_completed"] = job.get("status") == "completed"
        outs = (job.get("outputs") or {}).get("900") or {}
        images = outs.get("images") or []
        report["crop_count"] = len(images)
        report["checks"]["crops_saved"] = len(images) >= 1
        if job.get("status") != "completed":
            report["errors"].append(job.get("execution_error") or job.get("status"))
            report["job"] = {"status": job.get("status"), "execution_error": job.get("execution_error")}
    except Exception as err:
        report["checks"]["prompt_accepted"] = report["checks"].get("prompt_accepted", False)
        report["errors"].append(f"prompt: {err}")

    report["ok"] = all(v is True for k, v in report["checks"].items()) and not report["errors"]
    OUT.joinpath("result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
