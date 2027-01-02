"""Inventory + post-reload smoke for MiniMax H3 Face Fix (PixelAI) on MainPC."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "h3_face_fix_20261204"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:8188"

REQUIRED_PACKS = [
    "ComfyUI-H3-FaceFix-PixelAILabs",
    "ComfyUI-H3-FaceRefine",
    "ComfyUI-H3-NativeAudioLock",
    "MaskVidExperiments",
    "ComfyUI-VOSR2",
    "comfyui-kjnodes",
    "ComfyUI-VideoHelperSuite",
    "comfyui-impact-subpack",
]
REQUIRED_FILES = [
    "models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "models/loras/H3/minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors",
    "models/text_encoders/qwen3vl_32b_heretic_minimax_h3_nvfp4.safetensors",
    "models/vae/minimax_h3_video_vae_fp16.safetensors",
    "models/vae/minimax_h3_audio_vae_fp32.safetensors",
    "models/checkpoints/sam3.1_multiplex_fp16.safetensors",
    "models/ultralytics/segm/face_yolov8n.pt",
    "workflows/MiniMax H3 - Face Fix (PixelAI · MainPC).json",
    "user/default/workflows/MiniMax H3 - Face Fix (PixelAI · MainPC).json",
]
REQUIRED_NODE_TYPES = [
    "PixelAIH3FaceSizeFade",
    "H3FaceTrackCrop",
    "H3FaceStitch",
    "MiniMaxH3NativeAudioLock",
    "VOSR2ModelLoader",
    "VOSR2Upscale",
]


def get_json(path, timeout=60):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8")), r.status


def main():
    checks = {}
    for pack in REQUIRED_PACKS:
        checks[f"pack_{pack}"] = (ROOT / "custom_nodes" / pack).is_dir()
    for rel in REQUIRED_FILES:
        checks[f"file_{Path(rel).name}"] = (ROOT / rel).is_file()

    wf = json.loads((ROOT / "workflows/MiniMax H3 - Face Fix (PixelAI · MainPC).json").read_text(encoding="utf-8"))
    widgets = []
    for n in wf.get("nodes") or []:
        if n.get("type") in ("UNETLoader", "CLIPLoader", "VAELoader", "LoraLoaderModelOnly", "H3FaceTrackCrop", "PixelAIH3FaceSizeFade"):
            widgets.append({"type": n["type"], "widgets": n.get("widgets_values")})
    checks["workflow_mapped_unet"] = any(
        isinstance(w.get("widgets"), list) and w["widgets"] and "minimax_h3_ref2va_pruned_int8_convrot" in str(w["widgets"][0])
        for w in widgets if w["type"] == "UNETLoader"
    )
    checks["workflow_has_size_fade"] = any(n.get("type") == "PixelAIH3FaceSizeFade" for n in wf.get("nodes") or [])
    checks["workflow_identity_none"] = any(
        n.get("type") == "H3FaceTrackCrop" and "none" in (n.get("widgets_values") or [])
        for n in wf.get("nodes") or []
    )

    live_nodes = {}
    try:
        info, status = get_json("/object_info")
        checks["object_info"] = status == 200
        for name in REQUIRED_NODE_TYPES:
            live_nodes[name] = name in info
            checks[f"node_{name}"] = name in info
    except urllib.error.HTTPError as err:
        checks["object_info"] = False
        checks["object_info_error"] = err.code
    except Exception as err:
        checks["object_info"] = False
        checks["object_info_error"] = str(err)

    missing_nodes = [n for n, ok in live_nodes.items() if not ok]
    payload = {
        "ok": all(v is True for k, v in checks.items() if k.startswith(("pack_", "file_", "workflow_"))) and not missing_nodes,
        "checks": checks,
        "missing_live_nodes": missing_nodes,
        "needs_comfy_reload": bool(missing_nodes) or checks.get("object_info") is not True,
        "ready_test_path": {
            "workflow": "workflows/MiniMax H3 - Face Fix (PixelAI · MainPC).json",
            "steps": [
                "Reload ComfyUI so Face Fix custom nodes register",
                "Open the MainPC Face Fix workflow",
                "Set Load the clip to fix = finished H3 mp4",
                "Set Face picture = clear face/character photo",
                "Run; output H3_FaceFix_*.mp4 under output/",
            ],
            "frame_studio": "Not auto-wired into phone UI yet — Face Fix is a post-pass on finished clips. Use the desktop workflow above after Frame Studio video completes.",
        },
    }
    # Files/packs alone can be ready even before reload
    payload["install_ready"] = all(v is True for k, v in checks.items() if k.startswith(("pack_", "file_", "workflow_")))
    (OUT / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    raise SystemExit(0 if payload["install_ready"] else 1)


if __name__ == "__main__":
    main()
