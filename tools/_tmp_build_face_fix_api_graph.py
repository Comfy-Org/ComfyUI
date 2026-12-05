"""Convert MainPC Face Fix UI workflow → phone-studio API template graph."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / "workflows" / "MiniMax H3 - Face Fix (PixelAI · MainPC).json"
OUT = ROOT / "custom_nodes" / "comfyui-phone-studio" / "templates" / "face_fix.json"
BASE = "http://127.0.0.1:8188"
SKIP = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
LINK_ONLY = {
    "MODEL", "CLIP", "VAE", "IMAGE", "LATENT", "MASK", "AUDIO", "CONDITIONING",
    "CLIP_VISION", "H3FACEXFORM", "H3FACEPICK", "SAMPLER", "SIGMAS", "GUIDER",
    "NOISE", "VHS_BatchManager", "COMFY_AUTOGROW_V3", "COMFY_MATCHTYPE_V3",
}


def get_object_info():
    with urllib.request.urlopen(BASE + "/object_info", timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def widget_names(node_info):
    order = (node_info.get("input_order") or {})
    names = []
    for section in ("required", "optional"):
        for name in order.get(section) or []:
            spec = ((node_info.get("input") or {}).get(section) or {}).get(name)
            if not spec:
                continue
            typ = spec[0] if isinstance(spec, list) and spec else None
            if isinstance(typ, str) and (typ in LINK_ONLY or typ.startswith("COMFY_")):
                continue
            if typ == "INT" and isinstance(spec[1], dict) and spec[1].get("control_after_generate"):
                names.append(name)
                names.append(name)
                continue
            names.append(name)
    return names


def primitive_value(node):
    widgets = node.get("widgets_values")
    if isinstance(widgets, list) and widgets:
        return widgets[0]
    if isinstance(widgets, dict):
        for key in ("value", "string", "int", "float"):
            if key in widgets:
                return widgets[key]
        if widgets:
            return next(iter(widgets.values()))
    named = node.get("widgets_values_named") or {}
    if "value" in named:
        return named["value"]
    return None


def convert(wf, info):
    nodes = {n["id"]: n for n in (wf.get("nodes") or [])}
    links = {l[0]: l for l in (wf.get("links") or [])}
    graph = {}
    for node in wf.get("nodes") or []:
        ntype = node.get("type")
        if ntype in SKIP:
            continue
        nid = str(node["id"])
        node_info = info.get(ntype)
        if not node_info:
            raise SystemExit(f"missing object_info for {ntype}")
        inputs = {}
        for inp in node.get("inputs") or []:
            link = inp.get("link")
            name = inp.get("name")
            if link is None or name is None:
                continue
            L = links.get(link)
            if not L:
                continue
            src = nodes.get(L[1])
            if not src:
                continue
            if src.get("type") == "PrimitiveNode":
                val = primitive_value(src)
                if val is not None:
                    inputs[name] = val
                continue
            inputs[name] = [str(L[1]), int(L[2])]
        named = node.get("widgets_values_named")
        if isinstance(named, dict):
            for key, value in named.items():
                if key in ("videopreview", "upload", "control_after_generate"):
                    continue
                if key not in inputs and value is not None:
                    inputs[key] = value
        else:
            widgets = node.get("widgets_values")
            names = widget_names(node_info)
            if isinstance(widgets, dict):
                for key, value in widgets.items():
                    if key in ("videopreview",):
                        continue
                    if key not in inputs and value is not None:
                        inputs[key] = value
            elif isinstance(widgets, list):
                wi = 0
                for name in names:
                    if name in inputs:
                        continue
                    if wi >= len(widgets):
                        break
                    val = widgets[wi]
                    wi += 1
                    if isinstance(val, dict) and "hidden" in val:
                        continue
                    inputs[name] = val
        graph[nid] = {
            "class_type": ntype,
            "inputs": inputs,
            "_meta": {"title": node.get("title") or ntype},
        }
    return graph


def main():
    wf = json.loads(WF.read_text(encoding="utf-8"))
    info = get_object_info()
    graph = convert(wf, info)
    types = {n["class_type"] for n in graph.values()}
    for need in (
        "VHS_LoadVideo", "LoadImage", "H3FaceTrackCrop", "PixelAIH3FaceSizeFade",
        "H3FaceStitch", "MiniMaxH3ReferenceToVideo", "VHS_VideoCombine",
        "ResizeImageMaskNode",
    ):
        if need not in types:
            raise SystemExit(f"converted graph missing {need}")
    # Default placeholders that the phone UI overwrites.
    if "260" in graph:
        graph["260"]["inputs"]["video"] = "facefix_smoke_clip.mp4"
        graph["260"]["inputs"]["frame_load_cap"] = 0
    if "257" in graph:
        graph["257"]["inputs"]["image"] = "facefix_smoke_face.png"
    if "163" in graph:
        det = graph["163"]["inputs"].get("detector")
        if det == "face_yolov8n.pt":
            graph["163"]["inputs"]["detector"] = "segm\\face_yolov8n.pt"
    payload = {
        "name": "MiniMax H3 - Face Fix (PixelAI · MainPC)",
        "sha256": "",
        "graph": graph,
        "face_fix": {
            "video_node": "260",
            "face_node": "257",
            "track_node": "163",
            "resize_a": "258",
            "resize_b": "259",
            "h3_node": "164",
            "save_node": "192",
            "crop_preview_node": "184",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "nodes": len(graph), "out": str(OUT)}, ensure_ascii=False))
    for key in ("260", "257", "163", "164", "258", "259", "192", "148", "261"):
        n = graph.get(key, {})
        print(key, n.get("class_type"), sorted((n.get("inputs") or {}).keys()))


if __name__ == "__main__":
    main()
