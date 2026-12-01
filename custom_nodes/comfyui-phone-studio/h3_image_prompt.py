"""Write MiniMax H3 still-image prompts via Gemma edit_events (no browser Origin auth)."""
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
    sheet = bool(data.get("sheet"))
    # CPU-only Gemma writes are allowed while diffusion runs; never unload models mid-job.
    busy = _queue_busy()

    interview = _interview()
    await _release_stale_phone_h3(interview)
    # Kill any resident GPU Gemma worker before the CPU-only phone write.
    try:
        await interview.runtime.close()
    except Exception:
        pass
    if not busy:
        await asyncio.to_thread(free_generation_vram)

    sheet_note = (
        "\n캐릭터 시트는 <Picture 1> 정체성(얼굴·의상)만 유지하고, 시트 배치·회색 배경·포즈 전시는 버린 완성 장면으로 쓰세요."
        if sheet else ""
    )
    instruction = H3_IMAGE_WRITE[style] + sheet_note + "\n\n장면:\n" + prompt.strip()
    session_id = "phone-h3-" + uuid.uuid4().hex
    final = None
    try:
        async with asyncio.timeout(WRITE_TIMEOUT_SECONDS):
            # Local fallback uses n_gpu_layers=0 so 26B Gemma cannot CUDA OOM beside H3 TE residue.
            async with aclosing(interview.edit_events(
                instruction, prompt.strip(), session_id=session_id, allow_local_fallback=True,
                n_gpu_layers=0, media_type="image", target="일반 이미지", writing_style=style,
            )) as events:
                async for event in events:
                    if event.get("type") == "error":
                        return web.json_response(
                            {"error": event.get("message") or "프롬프트 작성 중 오류가 났습니다."},
                            status=500,
                        )
                    if event.get("type") == "result":
                        result = event.get("result") if isinstance(event.get("result"), dict) else {}
                        final = (result.get("positive_prompt") or "").strip()
                        break
    except TimeoutError:
        return web.json_response({"error": "Gemma 응답 시간이 초과되었습니다. 잠시 후 다시 시도해 주세요."}, status=504)
    except (ClientError, OSError, RuntimeError, ValueError) as error:
        message = str(error)
        if message.startswith(("다른 인터뷰", "이미지·영상 생성", "기존 Gemma", "Gemma 인터뷰", "수정 요청")):
            status = 409 if ("인터뷰" in message or "생성" in message) else 400
            code = "COMFYUI_BUSY" if status == 409 and "생성" in message else None
            payload = {"error": message}
            if code:
                payload["code"] = code
            return web.json_response(payload, status=status)
        return web.json_response({"error": "Gemma 연결을 확인한 뒤 다시 시도해 주세요."}, status=502)
    finally:
        try:
            await interview.runtime.close(session_id)
        except Exception:
            pass
        if not _queue_busy():
            await asyncio.to_thread(free_generation_vram)

    if not final:
        return web.json_response({"error": "Gemma4가 이미지 프롬프트를 반환하지 않았습니다."}, status=502)
    return web.json_response({"positive_prompt": final, "writing_style": style, "n_gpu_layers": 0})


def register(routes):
    routes.post("/mobile/prepare-vram")(prepare_vram)
    routes.post("/mobile/h3-image-prompt")(write_h3_image_prompt)
