"""Smoke: Frame Studio project create/select, folder root, output prefix path."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "mobile_project_assets_20261204"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8188"


def get_json(path, timeout=30):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.status


def post_json(path, payload, timeout=30):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        BASE + path, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.status


def wait_job(prompt_id, timeout=120):
    started = time.time()
    while time.time() - started < timeout:
        try:
            job, _ = get_json(f"/api/jobs/{prompt_id}", timeout=15)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                time.sleep(0.5)
                continue
            raise
        if job.get("status") in ("completed", "failed", "cancelled"):
            return job
        time.sleep(0.5)
    raise TimeoutError(prompt_id)


def main():
    report = {"ok": False, "checks": {}, "errors": []}
    studio = (ROOT / "custom_nodes/comfyui-phone-studio/studio.mjs").read_text(encoding="utf-8")
    report["checks"]["studio_has_project_controls"] = "projectControls" in studio and "applyProjectOutputPrefix" in studio
    report["checks"]["studio_has_project_picker"] = "프로젝트에서" in studio
    report["checks"]["module_exists"] = (ROOT / "custom_nodes/comfyui-phone-studio/phone_projects.py").is_file()

    name = "smoke-project-" + uuid.uuid4().hex[:8]
    try:
        created, status = post_json("/mobile/projects", {"name": name})
        report["checks"]["create_http"] = status == 200
        report["checks"]["create_active"] = created.get("active") is True
        report["project_id"] = created.get("id")
        report["project_path"] = created.get("path")
        folder = ROOT / "output" / "FrameStudio" / "Projects" / created["id"]
        report["checks"]["folder_created"] = folder.is_dir()

        listed, _ = get_json("/mobile/projects")
        report["checks"]["list_active"] = listed.get("active") == created["id"]

        folders, _ = get_json("/mobile/folders")
        root_ids = [r["id"] for r in folders.get("roots") or []]
        report["checks"]["folders_has_project"] = ("project:" + created["id"]) in root_ids

        # LoadImage + SaveImage into the project prefix (no diffusion models).
        face = "facefix_smoke_face.png"
        if not (ROOT / "input" / face).is_file():
            raise FileNotFoundError(face)
        prefix = f"FrameStudio/Projects/{created['id']}/smoke"
        graph = {
            "1": {"class_type": "LoadImage", "inputs": {"image": face}},
            "2": {
                "class_type": "SaveImage",
                "inputs": {"images": ["1", 0], "filename_prefix": prefix},
            },
        }
        queued, _ = post_json(
            "/prompt",
            {"prompt": graph, "client_id": str(uuid.uuid4()), "partial_execution_targets": ["2"]},
        )
        job = wait_job(queued["prompt_id"], timeout=90)
        report["checks"]["save_completed"] = job.get("status") == "completed"
        images = ((job.get("outputs") or {}).get("2") or {}).get("images") or []
        report["saved"] = images
        report["checks"]["saved_under_project"] = bool(
            images and str(images[0].get("subfolder") or "").replace("\\", "/").startswith(
                f"FrameStudio/Projects/{created['id']}"
            )
        )

        # Browse project root
        browsed, _ = get_json(
            "/mobile/browse?" + urllib.parse.urlencode({
                "kind": "image",
                "root": "project:" + created["id"],
                "path": "",
                "q": "",
                "offset": "0",
            })
        )
        names = [e["name"] for e in browsed.get("entries") or [] if not e.get("folder")]
        report["checks"]["browse_sees_save"] = any(n.startswith("smoke_") for n in names)

        # Select none, then re-select
        cleared, _ = post_json("/mobile/projects/select", {"id": None})
        report["checks"]["clear_active"] = cleared.get("active") is None
        selected, _ = post_json("/mobile/projects/select", {"id": created["id"]})
        report["checks"]["reselect"] = selected.get("active") == created["id"]

    except Exception as err:
        report["errors"].append(str(err))

    report["ok"] = all(v is True for v in report["checks"].values()) and not report["errors"]
    OUT.joinpath("result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
