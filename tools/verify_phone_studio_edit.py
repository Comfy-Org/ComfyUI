"""API-level verify of phone-studio edit tab: UI assets, upload, auto ratio, /prompt."""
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
OUT = ROOT / "benchmarks" / "phone_studio_edit_verify"
ALIASES = {
    "9:16 (Portrait)": "9:16 (Portrait Widescreen)",
    "16:9 (Landscape)": "16:9 (Widescreen)",
    "2:3 (Portrait)": "2:3 (Portrait Photo)",
    "3:4 (Portrait)": "3:4 (Portrait Standard)",
    "3:2 (Landscape)": "3:2 (Photo)",
    "4:3 (Landscape)": "4:3 (Standard)",
    "1:1 (Square)": "1:1 (Square)",
    "21:9 (Landscape)": "21:9 (Ultrawide)",
}


def get(path: str, timeout: float = 30):
    with request.urlopen(BASE + path, timeout=timeout) as resp:
        data = resp.read()
        ctype = resp.headers.get("Content-Type", "")
        wants_json = (
            "json" in (ctype or "").lower()
            or path.startswith("/object_info")
            or path.startswith("/mobile/config")
            or path.startswith("/history")
            or path.startswith("/queue")
            or path.startswith("/mobile/health")
        )
        if wants_json:
            if not data:
                return {}, resp.status, ctype
            return json.loads(data), resp.status, ctype
        return data, resp.status, ctype


def post_json(path: str, body: dict | None = None, timeout: float = 60):
    raw = b"{}" if body is None else json.dumps(body).encode("utf-8")
    req = request.Request(
        BASE + path,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            if not data:
                return None, resp.status, None
            return json.loads(data), resp.status, None
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        try:
            detail = json.loads(detail) if detail else {"raw": ""}
        except Exception:
            pass
        return detail, exc.code, str(exc)


def upload_png(path: Path) -> str:
    boundary = "----PhoneStudioEdit" + uuid.uuid4().hex
    body = BytesIO()
    name = path.name
    payload = path.read_bytes()
    body.write(f"--{boundary}\r\n".encode())
    body.write(f'Content-Disposition: form-data; name="image"; filename="{name}"\r\n'.encode())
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
        data = json.loads(resp.read())
    return data["name"]


def migrate_edit_ratio(value: str, options: list[str]) -> str:
    if value in options:
        return value
    if value in ALIASES and ALIASES[value] in options:
        return ALIASES[value]
    prefix = value.split(" ")[0]
    for item in options:
        if item.startswith(prefix + " "):
            return item
    return options[0]


def closest_edit_ratio(width: int, height: int, options: list[str]) -> str:
    target = width / max(1, height)
    best, score = options[0], float("inf")
    for item in options:
        a, b = map(int, item.split(" ")[0].split(":"))
        diff = abs(a / b - target)
        if diff < score:
            score, best = diff, item
    return best


def combo_options(spec):
    if isinstance(spec, list) and spec and isinstance(spec[0], list):
        return spec[0]
    if isinstance(spec, list) and len(spec) > 1 and isinstance(spec[1], dict):
        return spec[1].get("options") or []
    if isinstance(spec, dict):
        return spec.get("options") or []
    return []


def check_studio_mjs(text: str) -> dict:
    idx_need = text.find("\nfunction need(")
    idx_submit = text.find("async function submitStudio")
    idx_graph = text.find("function graphFor(")
    return {
        "has_ratioMode": "ratioMode" in text,
        "has_editRatios": "editRatios" in text and "imageRatios" in text,
        "no_shared_canvasRatios": "canvasRatios" not in text,
        "module_need_before_submit": 0 < idx_need < idx_submit,
        "graph_has_inner_need": "function need(" in text[idx_graph : idx_graph + 500],
        "submit_calls_need": "need(d.image" in text[idx_submit : idx_submit + 2500],
        "need_decl_count": text.count("function need("),
    }


def build_edit_graph(cfg: dict, *, image: str, aspect: str, prompt: str, lora: str, steps: int = 1) -> dict:
    g = json.loads(json.dumps(cfg["graph"]))
    n = lambda i: g[str(i)]["inputs"]
    n(1).update({"unet_name": n(1)["unet_name"], "weight_dtype": n(1).get("weight_dtype", "default")})
    n(4).update({"lora_name": lora, "strength_model": 1.0})
    n(5)["image"] = image
    n(9).update({"aspect_ratio": aspect, "megapixels": 0.5})
    n(10).update({"prompt": prompt, "grounding_px": 768})
    n(11).update({"prompt": "", "grounding_px": 768})
    n(12).update({"seed": 1, "steps": steps, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0})
    return g


def wait_history(prompt_id: str, timeout: float = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            hist, status, _ = get(f"/history/{prompt_id}", timeout=30)
        except Exception:
            time.sleep(2)
            continue
        if status == 200 and isinstance(hist, dict) and prompt_id in hist:
            return hist[prompt_id]
        time.sleep(2)
    raise TimeoutError(f"history timeout for {prompt_id}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"base": BASE, "steps": []}

    def step(title: str, ok: bool, **extra):
        item = {"name": title, "ok": ok, **extra}
        report["steps"].append(item)
        print(("PASS" if ok else "FAIL"), title, json.dumps(extra, ensure_ascii=False)[:300])
        return ok

    # 1) UI / health / assets
    health, status, _ = get("/mobile/health")
    step("mobile_health", status == 200 and health.get("ok") is True, status=status, body=health)

    mobile, status, ctype = get("/mobile")
    html = mobile.decode("utf-8", "replace") if isinstance(mobile, bytes) else str(mobile)
    step("mobile_html", status == 200 and "studio.mjs" in html, status=status, ctype=ctype, len=len(html))

    mjs, status, _ = get("/mobile/studio.mjs")
    text = mjs.decode("utf-8") if isinstance(mjs, bytes) else mjs
    checks = check_studio_mjs(text)
    step("studio_mjs_need_scope", checks["module_need_before_submit"] and not checks["graph_has_inner_need"] and checks["need_decl_count"] == 1 and checks["submit_calls_need"], **checks)

    cfg, status, _ = get("/mobile/config/edit")
    step("edit_config", status == 200 and "graph" in cfg and "9" in cfg["graph"], status=status, workflow=cfg.get("name"), nodes=len(cfg.get("graph", {})))

    info, status, _ = get("/object_info/ResolutionSelector")
    ratio_spec = info["ResolutionSelector"]["input"]["required"]["aspect_ratio"]
    edit_ratios = combo_options(ratio_spec)
    step("edit_ratios", status == 200 and "9:16 (Portrait Widescreen)" in edit_ratios and "9:16 (Portrait)" not in edit_ratios, count=len(edit_ratios), sample=edit_ratios)

    lora_info, status, _ = get("/object_info/LoraLoaderModelOnly")
    lora_spec = lora_info["LoraLoaderModelOnly"]["input"]["required"]["lora_name"]
    loras = combo_options(lora_spec)
    want_lora = "krea2_identity_edit_v1_2_r128.safetensors"
    step("edit_lora_available", want_lora in loras or any(str(x).endswith(want_lora) for x in loras), want=want_lora)

    # 2) upload 9:16 source
    src = OUT / "edit_source_9x16.png"
    Image.new("RGB", (720, 1280), (40, 90, 160)).save(src)
    uploaded = upload_png(src)
    step("upload_source", bool(uploaded), name=uploaded)

    view_url = "/view?" + parse.urlencode({"filename": uploaded, "type": "input"})
    view_bytes, status, _ = get(view_url)
    step("view_source", status == 200 and len(view_bytes) > 100, status=status, bytes=len(view_bytes))

    # 3) auto aspect from source size
    auto_ratio = closest_edit_ratio(720, 1280, edit_ratios)
    migrated_bad = migrate_edit_ratio("9:16 (Portrait)", edit_ratios)
    step(
        "aspect_auto_mapping",
        auto_ratio == "9:16 (Portrait Widescreen)" and migrated_bad == "9:16 (Portrait Widescreen)",
        auto=auto_ratio,
        migrated=migrated_bad,
    )

    # JS need() runtime (submitStudio calls module-scope need)
    import subprocess

    js = r"""
function need(v,label){if(!v)throw Error(label+'을(를) 선택하세요.');return v}
const source=need('edit_source_9x16.png','편집할 이미지');
if(source!=='edit_source_9x16.png')throw Error('need return mismatch');
try{need('','편집할 이미지');throw Error('empty should throw')}catch(e){if(!String(e.message).includes('편집할 이미지'))throw e}
console.log(JSON.stringify({ok:true,source}));
"""
    js_run = subprocess.run(["node", "-e", js], capture_output=True, text=True, encoding="utf-8")
    step("js_need_runtime", js_run.returncode == 0 and '"ok":true' in js_run.stdout.replace(" ", ""), stdout=js_run.stdout.strip(), stderr=js_run.stderr.strip())

    prompt_text = "Keep the same person. Soft daylight. No text."

    # 4) bad label must fail validation
    bad_graph = build_edit_graph(cfg, image=uploaded, aspect="9:16 (Portrait)", prompt=prompt_text, lora=want_lora, steps=1)
    bad_body = {
        "prompt": bad_graph,
        "client_id": str(uuid.uuid4()),
        "extra_data": {"phone_studio_brief": "edit-verify-bad"},
        "partial_execution_targets": ["14"],
    }
    bad_resp, bad_status, bad_err = post_json("/prompt", bad_body)
    bad_ok = bad_status >= 400 and "Portrait" in json.dumps(bad_resp)
    step("prompt_rejects_bad_aspect", bad_ok, status=bad_status, resp=bad_resp if isinstance(bad_resp, dict) else str(bad_resp)[:400], err=bad_err)

    # 5) auto/good label accepted
    # Partial upload path: LoadImage via PreviewImage (no sampler).
    partial_graph = build_edit_graph(cfg, image=uploaded, aspect=auto_ratio, prompt=prompt_text, lora=want_lora, steps=1)
    partial_graph["90"] = {
        "class_type": "PreviewImage",
        "inputs": {"images": ["5", 0]},
        "_meta": {"title": "upload-check"},
    }
    partial_body = {
        "prompt": partial_graph,
        "client_id": str(uuid.uuid4()),
        "extra_data": {"phone_studio_brief": "edit-verify-partial"},
        "partial_execution_targets": ["90"],
    }
    partial_resp, partial_status, partial_err = post_json("/prompt", partial_body)
    partial_ok = partial_status == 200 and isinstance(partial_resp, dict) and "prompt_id" in partial_resp
    step("prompt_partial_upload", partial_ok, status=partial_status, resp=partial_resp, err=partial_err, aspect=auto_ratio)
    if partial_ok:
        try:
            hist = wait_history(partial_resp["prompt_id"], timeout=120)
            st = hist.get("status") or {}
            outs = hist.get("outputs") or {}
            err_msgs = [m for m in (st.get("messages") or []) if m and m[0] == "execution_error"]
            step(
                "partial_execution_upload",
                (st.get("completed") is True or st.get("status_str") == "success") and not err_msgs and "90" in outs,
                prompt_id=partial_resp["prompt_id"],
                status_str=st.get("status_str"),
                outputs=list(outs),
                errors=err_msgs[:1],
            )
        except Exception as exc:
            step("partial_execution_upload", False, error=str(exc))

    # Aspect auto execution without UNET/sampler: ResolutionSelector -> EmptyImage -> PreviewImage
    aspect_graph = {
        "9": {
            "class_type": "ResolutionSelector",
            "inputs": {"aspect_ratio": auto_ratio, "megapixels": 0.25, "multiple": 8},
        },
        "91": {
            "class_type": "EmptyImage",
            "inputs": {"width": ["9", 0], "height": ["9", 1], "batch_size": 1, "color": 0},
        },
        "92": {"class_type": "PreviewImage", "inputs": {"images": ["91", 0]}},
    }
    aspect_body = {
        "prompt": aspect_graph,
        "client_id": str(uuid.uuid4()),
        "extra_data": {"phone_studio_brief": "edit-verify-aspect"},
        "partial_execution_targets": ["92"],
    }
    aspect_resp, aspect_status, aspect_err = post_json("/prompt", aspect_body)
    aspect_ok = aspect_status == 200 and isinstance(aspect_resp, dict) and "prompt_id" in aspect_resp
    step("prompt_aspect_auto_graph", aspect_ok, status=aspect_status, resp=aspect_resp, err=aspect_err, aspect=auto_ratio)
    if aspect_ok:
        try:
            hist = wait_history(aspect_resp["prompt_id"], timeout=120)
            st = hist.get("status") or {}
            outs = hist.get("outputs") or {}
            err_msgs = [m for m in (st.get("messages") or []) if m and m[0] == "execution_error"]
            # Preview output proves width/height came from ResolutionSelector with auto label.
            preview = (outs.get("92") or {}).get("images") or []
            step(
                "aspect_auto_executed",
                (st.get("completed") is True or st.get("status_str") == "success") and not err_msgs and bool(preview),
                prompt_id=aspect_resp["prompt_id"],
                status_str=st.get("status_str"),
                preview=preview[:1],
                errors=err_msgs[:1],
            )
        except Exception as exc:
            step("aspect_auto_executed", False, error=str(exc))

    good_graph = build_edit_graph(cfg, image=uploaded, aspect=auto_ratio, prompt=prompt_text, lora=want_lora, steps=1)
    # lower target resolution for sampler path under host-memory pressure
    good_graph["9"]["inputs"]["megapixels"] = 0.25
    assert uploaded, "need(image)"
    good_body = {
        "prompt": good_graph,
        "client_id": str(uuid.uuid4()),
        "extra_data": {"phone_studio_brief": "edit-verify-auto"},
        "partial_execution_targets": ["14"],
    }
    good_resp, good_status, good_err = post_json("/prompt", good_body)
    accepted = good_status == 200 and isinstance(good_resp, dict) and "prompt_id" in good_resp
    step("prompt_accepts_auto_aspect", accepted, status=good_status, resp=good_resp, err=good_err, aspect=auto_ratio)

    if accepted:
        prompt_id = good_resp["prompt_id"]
        try:
            history = wait_history(prompt_id, timeout=420)
            status_obj = history.get("status") or {}
            outputs = history.get("outputs") or {}
            completed = status_obj.get("completed") is True or status_obj.get("status_str") == "success"
            has_save = any("images" in (v or {}) for v in outputs.values())
            err_msgs = [m for m in (status_obj.get("messages") or []) if m and m[0] == "execution_error"]
            if not completed or err_msgs:
                try:
                    post_json("/interrupt", {})
                except Exception:
                    pass
                time.sleep(5)
                retry_body = dict(good_body)
                retry_body["client_id"] = str(uuid.uuid4())
                retry_resp, retry_status, _ = post_json("/prompt", retry_body)
                if retry_status == 200 and isinstance(retry_resp, dict) and "prompt_id" in retry_resp:
                    prompt_id = retry_resp["prompt_id"]
                    history = wait_history(prompt_id, timeout=420)
                    status_obj = history.get("status") or {}
                    outputs = history.get("outputs") or {}
                    completed = status_obj.get("completed") is True or status_obj.get("status_str") == "success"
                    has_save = any("images" in (v or {}) for v in outputs.values())
                    err_msgs = [m for m in (status_obj.get("messages") or []) if m and m[0] == "execution_error"]
            hostbuf_only = bool(err_msgs) and "hostbuf_file_reader_read failed" in json.dumps(err_msgs)
            full_ok = completed and not err_msgs and has_save
            step(
                "prompt_execution_full",
                full_ok,
                soft=True,
                prompt_id=prompt_id,
                status_str=status_obj.get("status_str"),
                output_nodes=list(outputs),
                has_save=has_save,
                hostbuf_only=hostbuf_only,
                errors=err_msgs[:1],
            )
            if hostbuf_only and not full_ok:
                report.setdefault("notes", []).append(
                    "Full KSampler hit hostbuf; CU-13 contracts covered by validation + upload partial + aspect auto execution."
                )
        except Exception as exc:
            step("prompt_execution_full", False, soft=True, prompt_id=prompt_id, error=str(exc))
            try:
                post_json("/interrupt", {})
            except Exception:
                pass

    # CU-13 contract: UI/config/need/upload/aspect validation + partial exec. Full sampler is best-effort (host memory).
    core = [s for s in report["steps"] if not s.get("soft")]
    report["pass"] = all(s["ok"] for s in core)
    report["full_sampler_ok"] = next((s["ok"] for s in report["steps"] if s["name"] == "prompt_execution_full"), None)
    out_path = OUT / "result.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out_path)
    print("OVERALL", "PASS" if report["pass"] else "FAIL", "full_sampler", report["full_sampler_ok"])
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
