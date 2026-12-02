"""Write MiniMax H3 still-image prompts via Gemma edit_events (HTTP + queued node)."""
import asyncio
from contextlib import aclosing
from pathlib import Path
import sys
import uuid

from aiohttp import ClientError, web
import comfy.model_management as model_management
from server import PromptServer

WRITE_TIMEOUT_SECONDS = 600
H3_IMAGE_WRITE = {
    "faithful": (
        "다음 장면 설명을 MiniMax H3 정지 이미지용 영문 프롬프트로만 충실히 번역·정리하세요. "
        "사용자가 쓰지 않은 조명·질감·소품·감정·스타일을 추가하지 마세요. "
        "영상·카메라 워크·타임라인·대사·음향 표현은 넣지 마세요. 결과 positive_prompt만 완성하세요."
    ),
    "enriched": (
        "다음 장면 설명을 MiniMax H3 정지 이미지용 영문 프롬프트로 번역하세요. "
        "사용자가 준 사실·수식어·제외 조건은 모두 유지하고, 실사 사진처럼 빛·질감·표정·공간감을 구체화해 보충하세요. "
        "새 인물·의상·소품은 만들지 마세요. 영상·카메라 워크·타임라인·대사·음향 표현은 넣지 마세요. "
        "결과 positive_prompt에 반영하세요."
    ),
}
H3_IMAGE_PRESETS = {
    "none": "",
    "pov": (
        "1인칭 POV 정지 사진으로 쓰세요. 촬영자 눈높이에서 보이는 손·팔·전방 장면만 묘사하고, "
        "관찰자 시점이나 촬영자 얼굴/전신은 넣지 마세요."
    ),
    "scene": (
        "캐릭터 시트는 얼굴·의상 정체성만 쓰고, 사용자가 적은 새 장면·행동으로 한 장의 완성 사진을 만드세요. "
        "시트 배치·회색 스튜디오 배경·포즈 전시는 버리세요."
    ),
    "iphone_flash": (
        "아이폰으로 찍은 스냅샷처럼 쓰세요. 온카메라 플래시가 주피사체를 밝히고 뒤에 딱딱한 그림자가 지며, "
        "살짝 과노출·작은 노이즈·핸드헬드 구도를 허용합니다. 시네마틱 조명으로 바꾸지 마세요."
    ),
}


def free_generation_vram():
    """Drop resident diffusion weights before Gemma or H3 on 16GB."""
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.empty_cache()
    except Exception:
        pass


def _interview():
    path = Path(__file__).resolve().parent.parent / "comfyui-gemma-interview" / "__init__.py"
    for module in tuple(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if isinstance(filename, str) and Path(filename).resolve() == path:
            return module
    raise RuntimeError("Gemma 인터뷰 기능을 불러오지 못했습니다. ComfyUI를 다시 시작해 주세요.")


def build_image_instruction(prompt, writing_style="faithful", preset="none", sheet=False):
    style = writing_style if writing_style in H3_IMAGE_WRITE else "faithful"
    # Legacy writer preset `sheet` (캐릭터 시트 · 정체성 유지) → scene.
    if preset == "sheet":
        preset = "scene"
    preset_key = preset if preset in H3_IMAGE_PRESETS else "none"
    parts = [H3_IMAGE_WRITE[style]]
    note = H3_IMAGE_PRESETS[preset_key]
    if note:
        parts.append(note)
    elif sheet:
        parts.append(H3_IMAGE_PRESETS["scene"])
    parts.append("장면:\n" + prompt.strip())
    return "\n".join(parts), style, preset_key


async def _release_stale_phone_h3(interview):
    """Cancel a dead phone-h3 write that still holds the shared interview lock."""
    lock = getattr(interview, "turn_lock", None)
    session = getattr(interview, "active_session", None)
    turn = getattr(interview, "active_turn", None)
    if lock is None or not lock.locked():
        return
    if not isinstance(session, str) or not session.startswith("phone-h3-"):
        return
    if turn is not None and not turn.done():
        turn.cancel()
    for _ in range(100):
        if not lock.locked():
            return
        await asyncio.sleep(0.05)


def _queue_busy():
    return bool(PromptServer.instance.prompt_queue.get_tasks_remaining())


async def write_image_prompt_text(prompt, writing_style="faithful", preset="none", sheet=False,
                                  *, queued_prompt_id=None, free_vram=True):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("장면 설명을 입력하세요.")
    instruction, style, preset_key = build_image_instruction(prompt, writing_style, preset, sheet)
    interview = _interview()
    await _release_stale_phone_h3(interview)
    try:
        await interview.runtime.close()
    except Exception:
        pass
    if free_vram:
        await asyncio.to_thread(free_generation_vram)
    session_id = "phone-h3-" + uuid.uuid4().hex
    final = None
    try:
        async with asyncio.timeout(WRITE_TIMEOUT_SECONDS):
            async with aclosing(interview.edit_events(
                instruction, prompt.strip(), session_id=session_id, allow_local_fallback=True,
                queued_prompt_id=queued_prompt_id, n_gpu_layers=0, media_type="image",
                target="일반 이미지", writing_style=style,
            )) as events:
                async for event in events:
                    if event.get("type") == "error":
                        raise RuntimeError(event.get("message") or "프롬프트 작성 중 오류가 났습니다.")
                    if event.get("type") == "result":
                        result = event.get("result") if isinstance(event.get("result"), dict) else {}
                        final = (result.get("positive_prompt") or "").strip()
                        break
    finally:
        try:
            await interview.runtime.close(session_id)
        except Exception:
            pass
        if free_vram and not _queue_busy():
            await asyncio.to_thread(free_generation_vram)
    if not final:
        raise RuntimeError("Gemma4가 이미지 프롬프트를 반환하지 않았습니다.")
    return {"positive_prompt": final, "writing_style": style, "preset": preset_key, "n_gpu_layers": 0}


async def prepare_vram(request):
    if _queue_busy():
        return web.json_response(
            {"error": "PC가 생성 중입니다. 대기열이 끝난 뒤 다시 시도하세요.", "code": "COMFYUI_BUSY"},
            status=409,
        )
    await asyncio.to_thread(free_generation_vram)
    return web.json_response({"ok": True})


async def write_h3_image_prompt(request):
    try:
        data = await request.json()
    except Exception:
        return web.json_response({"error": "요청 형식이 올바르지 않습니다."}, status=400)
    if not isinstance(data, dict):
        return web.json_response({"error": "요청 형식이 올바르지 않습니다."}, status=400)
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return web.json_response({"error": "장면 설명을 입력하세요."}, status=400)
    style = data.get("writing_style") if data.get("writing_style") in H3_IMAGE_WRITE else "faithful"
    preset = data.get("preset")
    if preset == "sheet":
        preset = "scene"
    preset = preset if preset in H3_IMAGE_PRESETS else "none"
    sheet = bool(data.get("sheet"))
    busy = _queue_busy()
    try:
        result = await write_image_prompt_text(
            prompt, style, preset, sheet, free_vram=not busy,
        )
    except TimeoutError:
        return web.json_response({"error": "Gemma 응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."}, status=504)
    except (ClientError, OSError, RuntimeError, ValueError) as error:
        message = str(error)
        if message.startswith(("다른 인터뷰", "이미지·영상 생성", "기존 Gemma", "Gemma 인터뷰", "수정 요청", "장면 설명")):
            status = 409 if ("인터뷰" in message or "생성" in message) else 400
            payload = {"error": message}
            if status == 409 and "생성" in message:
                payload["code"] = "COMFYUI_BUSY"
            return web.json_response(payload, status=status)
        return web.json_response({"error": "Gemma 연결을 확인한 뒤 다시 시도해 주세요."}, status=502)
    return web.json_response(result)


def register(routes):
    routes.post("/mobile/prepare-vram")(prepare_vram)
    routes.post("/mobile/h3-image-prompt")(write_h3_image_prompt)
