"""Static checks: H3 image prompt writing uses mobile Gemma bridge, not Origin-gated turn."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
studio = (ROOT / "custom_nodes/comfyui-phone-studio/studio.mjs").read_text(encoding="utf-8")
init = (ROOT / "custom_nodes/comfyui-phone-studio/__init__.py").read_text(encoding="utf-8")
bridge = (ROOT / "custom_nodes/comfyui-phone-studio/h3_image_prompt.py").read_text(encoding="utf-8")
writer = (ROOT / "custom_nodes/ComfyUI-MiniMaxH3-Prompt-Writer/backend/assembly.py").read_text(encoding="utf-8")
gemma = (ROOT / "custom_nodes/comfyui-gemma-interview/__init__.py").read_text(encoding="utf-8")

checks = {
    "writeImageH3Prompt defined": "async function writeImageH3Prompt" in studio,
    "uses mobile h3-image-prompt": "/mobile/h3-image-prompt" in studio,
    "no browser gemma turn for H3 image": "/gemma_interview/turn" not in studio.replace("Avoid /gemma_interview/turn", ""),
    "UI dam/enrich": "['faithful','담백']" in studio and "['enriched','풍성 보충']" in studio,
    "prepareEngineVram uses mobile prepare-vram": "/mobile/prepare-vram" in studio,
    "prepareEngineVram double /free": studio.count("unload_models:true,free_memory:true") >= 2
        or studio.count("unload_models:true") >= 2,
    "bridge registers routes": "register_h3_image_prompt" in init,
    "bridge uses edit_events": "edit_events" in bridge,
    "bridge frees VRAM": "unload_all_models" in bridge and "empty_cache" in bridge,
    "turn still Origin-gated": "require_same_origin(request)" in gemma and 'routes.post("/gemma_interview/turn")' in gemma,
    "H3 Writer remains video": "T2VA" in writer and "duration_seconds" in writer,
    "submit uses writeImageH3Prompt": "await writeImageH3Prompt(d)" in studio,
}

attach = studio[studio.find("async function attachQueuedWriter"): studio.find("async function writerResult")]
checks["attachQueuedWriter has no image_h3 branch"] = "image_h3" not in attach
gstart = studio.find("if(k==='image_h3'){", studio.find("function graphFor"))
gend = studio.find("if(k==='image'){", gstart)
checks["graphFor image_h3 has no Writer node"] = "H3QueuedPromptWriter" not in studio[gstart:gend]

failed = [name for name, ok in checks.items() if not ok]
print("PASS" if not failed else "FAIL")
for name, ok in checks.items():
    print(("OK" if ok else "XX"), name)
if failed:
    raise SystemExit(1)
