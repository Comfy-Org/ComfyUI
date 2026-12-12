"""Reuse the exact final English text for the mobile Krea writer's effective inputs."""
import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

CACHE_NODE = "PhoneStudioKreaPromptReuse"


def signature(graph):
    n = lambda i: graph[str(i)]["inputs"]
    if (graph["4"]["class_type"] != "KreaSheetTextEncode" or n(4)["text"] != ["19", 0]
            or graph["70"]["class_type"] != "KreaSheetPrompt" or n(65)["source"] != ["70", 0]
            or n(70)["text"] != n(4)["text"] or n(70)["layout"] != n(4)["layout"]):
        raise ValueError("unrecognized writer graph")
    branch = n(19)["index"]
    style = n(29)["value"]
    if branch not in (0, 1) or style not in (0, 1):
        raise ValueError("unrecognized writer mode")
    writer_id = "13" if branch else "10"
    writer = graph[writer_id]
    rule_id = 32 + 2 * branch + style
    rule_switch = n(30 + branch)
    if (n(19)[f"value{branch}"] != [writer_id, 0] or n(4)["layout"] != ["64", 0]
            or rule_switch["index"] != ["29", 0] or rule_switch[f"value{style}"] != [str(rule_id), 0]
            or n(66)["string_a"] != ["67", 0] or n(66)["string_b"] != ["68", 0]):
        raise ValueError("unrecognized writer inputs")
    if branch and writer["inputs"].get("image") != ["12", 0]:
        raise ValueError("unrecognized image source")
    # File content is hashed after LoadImage runs. An uploaded copy under another name is equivalent.
    version = 4 if str(n(64).get("preset","")).startswith("캐릭터 시트") else 2 if branch else 1
    facts = [version, branch, style, writer["class_type"], writer["inputs"], n(67)["value"], n(68)["value"],
             n(66), n(rule_id)["value"], n(64), n(69) if branch else None]
    if not branch and "image" in writer["inputs"]:
        raise ValueError("unexpected image on text writer")
    return hashlib.sha256(json.dumps(facts, ensure_ascii=False, sort_keys=True).encode()).hexdigest(), branch


def stored(directory, key, value=None):
    path = Path(directory) / "phone_studio_prompt_cache.sqlite3"
    with closing(sqlite3.connect(path, timeout=5)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS prompts (id TEXT PRIMARY KEY, english TEXT NOT NULL)")
        if value is not None:
            db.execute("INSERT OR IGNORE INTO prompts VALUES (?,?)", (key, value))
            db.commit()
        row = db.execute("SELECT english FROM prompts WHERE id=?", (key,)).fetchone()
    return row[0] if row else None


def attach_cache(payload):
    if not payload.get("extra_data", {}).get("phone_studio_prompt_reuse"):
        return payload
    graph = payload.get("prompt", {})
    try:
        identity, branch = signature(graph)
    except (KeyError, TypeError, ValueError):
        return payload
    key = str(max(int(k) for k in graph if k.isdecimal()) + 1)
    inputs = {"signature": identity, "written": ["70", 0]}
    if branch:
        inputs["image"] = graph["13"]["inputs"]["image"]
    graph[key] = {"class_type": CACHE_NODE, "inputs": inputs}
    graph["65"]["inputs"]["source"] = [key, 0]
    # The stored string already includes the sheet layout. Encode it once using the selected CLIP.
    graph["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": [key, 0], "clip": graph["4"]["inputs"]["clip"]}}
    return payload


class PromptReuse:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"signature": ("STRING",), "written": ("STRING", {"forceInput": True, "lazy": True})},
                "optional": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "resolve"
    CATEGORY = "Phone Studio"

    @staticmethod
    def lookup(signature, image, value=None):
        import folder_paths
        if image is not None:
            pixels = image.detach().cpu().contiguous().numpy()
            digest = hashlib.sha256(repr((signature, pixels.shape, str(pixels.dtype))).encode())
            digest.update(memoryview(pixels).cast("B"))
            signature = digest.hexdigest()
        try:
            return stored(folder_paths.get_user_directory(), signature, value)
        except sqlite3.Error as error:
            logging.warning("Phone Studio prompt cache unavailable: %s", error)
            return value

    def check_lazy_status(self, signature, written=None, image=None):
        return ["written"] if written is None and self.lookup(signature, image) is None else []

    def resolve(self, signature, written=None, image=None):
        valid = written if isinstance(written, str) and written.strip() else None
        cached = self.lookup(signature, image, valid)
        return (cached if cached is not None else written,)
