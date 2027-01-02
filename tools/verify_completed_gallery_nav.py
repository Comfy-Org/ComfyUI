#!/usr/bin/env python3
"""Check completed-result gallery prev/next markers in served studio assets."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    base = "http://100.85.179.0:8188"
    js = urllib.request.urlopen(base + "/mobile/studio.mjs", timeout=20).read().decode("utf-8", "replace")
    css = urllib.request.urlopen(base + "/mobile/studio.css", timeout=20).read().decode("utf-8", "replace")
    checks = {
        "gallery_labels": "prevLabel='이전'" in js and "nextLabel='이후'" in js,
        "gallery_title_row": "function resultTitleRow" in js and "최근 결과" in js,
        "gallery_comment": "Gallery prev/next across completed result" in js,
        "queue_gallery": "gallery:true" in js,
        "no_story_on_nav": "storyPhotoButtons" not in js and "omitStory" not in js,
        "story_slots_under_image": "이전 사진으로" in js and "useAsStoryPhoto(item,'image')" in js,
        "skip_failed": "skipFailed" in js,
        "nav_layout": "result-title-row" in css,
    }
    out = ROOT / "benchmarks/completed_gallery_nav_20261202/result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"ok": all(checks.values()), "checks": checks}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))
    raise SystemExit(0 if payload["ok"] else 1)


if __name__ == "__main__":
    main()
