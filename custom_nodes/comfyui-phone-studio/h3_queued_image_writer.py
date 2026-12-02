"""Run Gemma4 still-image prompt writing when the Comfy queue reaches this job."""
import asyncio
import time

import comfy.model_management as memory
from comfy_execution.utils import get_executing_context
from server import PromptServer

from . import h3_image_prompt


class H3QueuedImagePromptWriter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "brief": ("STRING", {"multiline": True}),
            "writing_style": (["faithful", "enriched"],),
            "preset": (["none", "scene", "pov", "iphone_flash"],),
            "sheet": ("BOOLEAN", {"default": True}),
            "auto_vram": ("BOOLEAN", {"default": True}),
        }}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("작성한 프롬프트",)
    FUNCTION = "write"
    CATEGORY = "phone studio"

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def write(self, brief, writing_style, preset, sheet, auto_vram):
        if not isinstance(brief, str) or not brief.strip():
            raise ValueError("장면 설명을 입력하세요.")
        context = get_executing_context()
        queued_prompt_id = getattr(context, "prompt_id", None) if context else None
        if auto_vram:
            memory.unload_all_models()
            memory.soft_empty_cache()
        loop = PromptServer.instance.loop
        future = asyncio.run_coroutine_threadsafe(
            h3_image_prompt.write_image_prompt_text(
                brief, writing_style, preset, sheet,
                queued_prompt_id=queued_prompt_id, free_vram=False,
            ),
            loop,
        )
        while not future.done():
            memory.throw_exception_if_processing_interrupted()
            time.sleep(0.2)
        memory.throw_exception_if_processing_interrupted()
        result = future.result()
        text = (result.get("positive_prompt") or "").strip()
        if not text:
            raise RuntimeError("Gemma4가 이미지 프롬프트를 반환하지 않았습니다.")
        return {"ui": {"text": [text]}, "result": (text,)}
