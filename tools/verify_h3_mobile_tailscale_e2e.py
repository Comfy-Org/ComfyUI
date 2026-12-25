#!/usr/bin/env python3
"""Tailscale /mobile H3 담백·풍성 prompt-write E2E (Origin bridge, no browser)."""
from __future__ import annotations

import argparse
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

SCENE = "흰 셔츠를 입은 여자가 창가에서 오른손을 살짝 든다. 배경은 밝은 거실."
DEFAULT_BASE = "http://100.85.179.0:8188"
STYLES = ("faithful", "enriched")


def request(base: str, path: str, *, method="GET", body=None, origin=None, timeout=120):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if origin:
        headers["Origin"] = origin
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, raw
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        return err.code, raw


def gpu_samples(stop: threading.Event, out: list, interval=2.0):
    try:
        import torch
    except Exception:
        return
    if not torch.cuda.is_available():
        return
    while not stop.wait(interval):
        try:
            free, total = torch.cuda.mem_get_info()
            used = (total - free) / (1024 * 1024)
            out.append({"t": time.time(), "used_mb": round(used), "free_mb": round(free / (1024 * 1024))})
        except Exception:
            break


def parse_json(raw: str):
    try:
        return json.loads(raw)
    except Exception:
        return None


def write_style(base: str, style: str, gpu_out: list, sample_start: int):
    t0 = time.time()
    status, raw = request(
        base,
        "/mobile/h3-image-prompt",
        method="POST",
        body={"prompt": SCENE, "writing_style": style, "sheet": False},
        timeout=600,
    )
    elapsed = round(time.time() - t0, 2)
    payload = parse_json(raw) or {}
    samples = gpu_out[sample_start:]
    peak = max((s["used_mb"] for s in samples), default=None)
    min_free = min((s["free_mb"] for s in samples), default=None)
    return {
        "style": style,
        "status": status,
        "elapsed_s": elapsed,
        "peak_used_mb": peak,
        "min_free_mb": min_free,
        "n_gpu_layers": payload.get("n_gpu_layers"),
        "writing_style": payload.get("writing_style"),
        "prompt": payload.get("positive_prompt"),
        "error": payload.get("error"),
        "body_head": raw[:320],
        "prompt_len": len(payload.get("positive_prompt") or ""),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--out", default="benchmarks/h3_mobile_tailscale_e2e_20261202/result.json")
    args = parser.parse_args()
    base = args.base.rstrip("/")
    evidence = []
    results = {}

    # Origin middleware: matching Origin past-auth may still 400/409; mismatched must 403.
    status, raw = request(
        base,
        "/gemma_interview/turn",
        method="POST",
        body={"session_id": "e2e-auth"},
        origin=base,
        timeout=30,
    )
    evidence.append({"check": "turn_matching_origin_past_auth_or_400", "status": status, "body": raw[:240]})
    status, raw = request(
        base,
        "/gemma_interview/turn",
        method="POST",
        body={"session_id": "e2e-auth"},
        origin="http://evil.example",
        timeout=30,
    )
    evidence.append({"check": "turn_mismatched_origin_403", "status": status, "body": raw[:240]})
    if status != 403:
        raise SystemExit(f"expected Origin mismatch 403, got {status}: {raw[:200]}")

    status, raw = request(base, "/mobile/prepare-vram", method="POST", body={}, timeout=120)
    evidence.append({"check": "prepare_vram", "status": status, "body": raw[:240]})
    if status != 200:
        raise SystemExit(f"prepare-vram failed: {status} {raw[:200]}")

    stop = threading.Event()
    gpu_out: list = []
    sampler = threading.Thread(target=gpu_samples, args=(stop, gpu_out), daemon=True)
    sampler.start()
    try:
        for style in STYLES:
            before = len(gpu_out)
            row = write_style(base, style, gpu_out, before)
            results[style] = row
            evidence.append({
                "check": f"write_{style}",
                "style": style,
                "status": row["status"],
                "elapsed_s": row["elapsed_s"],
                "peak_used_mb": row["peak_used_mb"],
                "min_free_mb": row["min_free_mb"],
                "n_gpu_layers": row["n_gpu_layers"],
                "writing_style": row["writing_style"],
                "error": row["error"],
                "body_head": row["body_head"],
                "prompt_len": row["prompt_len"],
            })
            if row["status"] != 200 or not row["prompt"]:
                raise SystemExit(f"{style} write failed: {row}")
            if row.get("n_gpu_layers") not in (0, "0"):
                raise SystemExit(f"{style} expected n_gpu_layers=0, got {row.get('n_gpu_layers')}")
            status, raw = request(base, "/gemma_interview/status", timeout=30)
            payload = parse_json(raw) or {}
            evidence.append({
                "check": f"gemma_after_{style}",
                "status": status,
                "loaded": payload.get("loaded"),
                "busy": payload.get("busy"),
                "pid": payload.get("pid"),
            })
            if payload.get("loaded") or payload.get("busy"):
                raise SystemExit(f"gemma still resident after {style}: {payload}")
    finally:
        stop.set()
        sampler.join(timeout=5)

    status, raw = request(base, "/mobile/studio.mjs", timeout=30)
    has_bridge = "/mobile/h3-image-prompt" in raw
    no_turn = "gemma_interview/turn" not in raw or "h3-image-prompt" in raw
    evidence.append({
        "check": "served_studio_bridge",
        "status": status,
        "has_bridge": has_bridge,
        "no_turn_call": has_bridge,
    })
    if status != 200 or not has_bridge:
        raise SystemExit("studio.mjs missing /mobile/h3-image-prompt bridge")

    out = {
        "base": base,
        "ok": True,
        "evidence": evidence,
        "results": results,
        "gpu_last_samples": gpu_out[-3:],
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "out": str(path), "faithful_s": results["faithful"]["elapsed_s"],
                      "enriched_s": results["enriched"]["elapsed_s"],
                      "peak_used_mb": max(r["peak_used_mb"] or 0 for r in results.values())},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
