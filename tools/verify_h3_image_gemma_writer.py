"""Static checks: H3 image prompt writing uses Gemma4 image edit, not video Writer."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
studio = (ROOT / "custom_nodes/comfyui-phone-studio/studio.mjs").read_text(encoding="utf-8")
writer = (ROOT / "custom_nodes/ComfyUI-MiniMaxH3-Prompt-Writer/backend/assembly.py").read_text(encoding="utf-8")

checks = {
    "writeImageH3Prompt defined": "async function writeImageH3Prompt" in studio,
    "H3_IMAGE_WRITE styles": "H3_IMAGE_WRITE" in studio and "faithful:" in studio and "enriched:" in studio,
    "UI dam/enrich": "['faithful','담백']" in studio and "['enriched','풍성 보충']" in studio,
    "gemma turn endpoint": "/gemma_interview/turn" in studio,
    "image media_type": "media_type:'image'" in studio,
    "edit interview_mode": "interview_mode:'edit'" in studio,
    "prepareEngineVram used": studio.count("prepareEngineVram") >= 3,
    "submit uses writeImageH3Prompt": "await writeImageH3Prompt(d)" in studio,
    "video/extend keep queued writer": "attachQueuedWriter(graph,k,d)" in studio,
    "H3 Writer remains video (T2VA/duration)": "T2VA" in writer and "duration_seconds" in writer and "VIDEO_AUDIO" in writer,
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
