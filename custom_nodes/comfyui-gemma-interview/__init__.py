import asyncio
from contextlib import aclosing, suppress
import json
from pathlib import Path

from aiohttp import ClientConnectionError, ClientPayloadError, web
from comfy import model_management
import gemma_remote_client as gemma_remote
from comfy_api.latest import ComfyExtension, io
import folder_paths
from server import PromptServer
from .runtime import InterviewRuntime
from .reference import ROLES, validate_reference
from .interview import request_rules, remote_choice_rules, finish_edit, remove_format_questions, apply_detail_interview, apply_camera_requirement, choice_repair, normalize_detail_cards, effective_preset, prompt_preset_rules, WORKFLOW_STRUCTURED_OUTPUT_RULES


WEB_DIRECTORY = "./web"
MODEL_DIR = Path(folder_paths.models_dir, "llm").resolve()
turn_lock = asyncio.Lock()
runtime = InterviewRuntime()
active_turn = None
active_session = None


def model_names():
    if gemma_remote.settings():
        return [gemma_remote.MODEL_NAME]
    if not MODEL_DIR.is_dir():
        return []
    return sorted(p.relative_to(MODEL_DIR).as_posix() for p in MODEL_DIR.rglob("*.gguf")
                  if "gemma" in p.name.lower() and "mmproj" not in p.name.lower())


class GemmaInterviewPrompt(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GemmaInterviewPrompt", display_name="Gemma 4 · 이미지 / 영상 프롬프트 인터뷰",
            category="Gemma/Interview", is_output_node=True,
            description="인터뷰 열기에서 이미지 / 영상과 생성 모델을 선택하세요. STRING 출력을 생성 노드에 연결할 수 있습니다.",
            inputs=[
                io.String.Input("positive_prompt", multiline=True, default="", dynamic_prompts=False),
                io.String.Input("negative_prompt", multiline=True, default="", dynamic_prompts=False),
                io.String.Input("interview_json", multiline=True, default="{}", advanced=True, dynamic_prompts=False),
            ],
            outputs=[io.String.Output("positive"), io.String.Output("negative"), io.String.Output("interview")],
        )

    @classmethod
    def execute(cls, positive_prompt, negative_prompt, interview_json):
        if not positive_prompt.strip():
            raise ValueError("먼저 '인터뷰 열기'에서 이미지 또는 영상 아이디어를 입력해 주세요.")
        return io.NodeOutput(positive_prompt, negative_prompt, interview_json, ui={"text": [positive_prompt]})


@PromptServer.instance.routes.get("/gemma_interview/models")
async def models(request):
    return web.json_response({"models": model_names(), "backend": "mac" if gemma_remote.settings() else "local", "connection": gemma_remote.connection_info(), "reference_supported": True, "multi_reference_supported": True, "reference_roles": list(ROLES)})


def require_same_origin(request):
    if request.headers.get("Origin") and request.headers["Origin"].rstrip("/") != f"{request.scheme}://{request.host}":
        raise web.HTTPForbidden(text="같은 ComfyUI 화면에서 요청해 주세요.")


@PromptServer.instance.routes.post("/gemma_interview/connection")
async def connection(request):
    require_same_origin(request)
    if turn_lock.locked():
        return web.json_response({"error": "응답이 끝난 뒤 연결 위치를 바꿔 주세요."}, status=409)
    try:
        data = await request.json()
        if not isinstance(data, dict) or type(data.get("enabled")) is not bool:
            raise ValueError("연결 상태는 켜기 또는 끄기여야 합니다.")
        async with turn_lock:
            if data["enabled"]:
                # Probe before committing so a failed connection leaves local mode available.
                current = json.loads(gemma_remote.CONFIG_PATH.read_text(encoding="utf-8-sig"))
                await gemma_remote.async_status(gemma_remote.validate_settings(current))
            await runtime.close()
            info = gemma_remote.set_enabled(data["enabled"])
        return web.json_response({"connection": info, "backend": "mac" if info["enabled"] else "local", "models": model_names()})
    except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as error:
        return web.json_response({"error": str(error)}, status=400)


async def backend_status():
    remote = gemma_remote.settings()
    if remote:
        try:
            return await gemma_remote.async_status(remote)
        except (OSError, RuntimeError, asyncio.TimeoutError) as error:
            return {"loaded": False, "backend": "mac", "error": str(error)}
    return runtime.status()


@PromptServer.instance.routes.get("/gemma_interview/status")
async def status(request):
    return web.json_response({**await backend_status(), "busy": turn_lock.locked()}, headers={"Cache-Control": "no-store"})


@PromptServer.instance.routes.post("/gemma_interview/release")
async def release(request):
    require_same_origin(request)
    try:
        data = await request.json()
        owner = data.get("session_id") if isinstance(data, dict) else None
        if not isinstance(owner, str) or not owner or len(owner) > 128:
            raise ValueError("인터뷰 세션이 올바르지 않습니다.")
    except (ValueError, TypeError) as error:
        return web.json_response({"error": str(error)}, status=400)
    if active_turn is not None:
        if active_session != owner:
            return web.json_response({**await backend_status(), "busy": True})
        active_turn.cancel()
    async with turn_lock:
        await runtime.close(owner)
    return web.json_response({**await backend_status(), "busy": turn_lock.locked()})


async def cleanup_runtime(app):
    await runtime.close()


PromptServer.instance.app.on_cleanup.append(cleanup_runtime)


def validate_turn(data):
    if not isinstance(data, dict):
        raise ValueError("인터뷰 요청은 JSON 객체여야 합니다.")
    names = model_names()
    if data.get("model") not in names:
        raise ValueError("사용 가능한 Gemma GGUF 모델을 선택해 주세요.")
    model_path = (MODEL_DIR / data["model"]).resolve()
    if not model_path.is_relative_to(MODEL_DIR):
        raise ValueError("모델 경로가 models/llm 폴더 밖에 있습니다.")
    history = data.get("history")
    if not isinstance(history, list) or not history or len(history) > 80:
        raise ValueError("대화가 없거나 너무 깁니다. 세션을 내보내고 새 인터뷰를 시작해 주세요.")
    for item in history:
        if not isinstance(item, dict) or item.get("role") not in ("user", "assistant") or not isinstance(item.get("content"), str):
            raise ValueError("대화 형식이 올바르지 않습니다.")
    if history[-1]["role"] != "user":
        raise ValueError("마지막 메시지는 사용자 답변이어야 합니다.")
    if not isinstance(data.get("draft"), dict) or not isinstance(data.get("target"), str):
        raise ValueError("초안 형식이 올바르지 않습니다.")
    preset = data["draft"].get("prompt_preset", "none")
    if not isinstance(preset, str) or preset not in ("none", "krea2_people"):
        raise ValueError("프롬프트 작성 프리셋이 올바르지 않습니다.")
    draft = {key: value for key, value in data["draft"].items()
             if key not in ("prompt_writing_instructions", "_workflow_structured_output")}
    if data["draft"].get("interview_mode", "conversation") not in ("choices", "conversation", "edit"):
        raise ValueError("작성 방식이 올바르지 않습니다.")
    confirmed = data["draft"].get("detail_confirmed", [])
    if not isinstance(confirmed, list) or any(not isinstance(key, str) for key in confirmed):
        raise ValueError("필수 인터뷰 확인 상태가 올바르지 않습니다.")
    media_type = data.get("media_type", "video")
    if media_type not in ("image", "video"):
        raise ValueError("이미지 또는 영상 모드를 선택해 주세요.")
    n_cpu_moe = data.get("n_cpu_moe", 12)
    if type(n_cpu_moe) is not int or not 0 <= n_cpu_moe <= 128:
        raise ValueError("CPU 전문가 레이어 수는 0~128 정수여야 합니다.")
    session_id = data.get("session_id", "legacy")
    if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
        raise ValueError("인터뷰 세션이 올바르지 않습니다.")
    release_after = data.get("release_after", False)
    if type(release_after) is not bool:
        raise ValueError("모델 해제 옵션은 참 또는 거짓이어야 합니다.")
    task = data.get("task", "interview")
    if task not in ("interview", "reference_analysis"):
        raise ValueError("인터뷰 작업 종류가 올바르지 않습니다.")
    reference_value = None if data["draft"].get("interview_mode") == "edit" and task == "interview" else data.get("reference")
    reference = validate_reference(reference_value, folder_paths.get_input_directory(), model_path, media_type)
    if task == "reference_analysis" and reference is None:
        raise ValueError("먼저 참조 이미지를 첨부해 주세요.")
    if task == "interview" and reference and "images" in reference and any(slot["analysis"] is None for slot in reference["images"].values()):
        raise ValueError("첨부한 이미지의 역할별 분석을 먼저 완료해 주세요.")
    if reference is not None:
        n_cpu_moe = max(n_cpu_moe, 24)
    return {"model_path": str(model_path), "history": history, "draft": draft,
            "target": data["target"], "media_type": media_type, "n_cpu_moe": n_cpu_moe,
            "session_id": session_id, "release_after": release_after, "task": task, "reference": reference,
            "request_rules": request_rules(draft, data["target"], media_type),
            "prompt_preset_rules": prompt_preset_rules(draft, data["target"], media_type),
            "choice_rules": remote_choice_rules(draft, media_type)}


def prepare_local_edit(queued_prompt_id, *, allow_cpu_beside_queue=False):
    queue = PromptServer.instance.prompt_queue
    busy = bool(queue.get_tasks_remaining())
    if queued_prompt_id is not None:
        running, _pending = queue.get_current_queue()
        allowed = len(running) == 1 and running[0][1] == queued_prompt_id
    elif allow_cpu_beside_queue:
        # Phone H3 image writes use n_gpu_layers=0; do not block or unload mid-generation.
        allowed = True
    else:
        allowed = not busy
    if not allowed:
        raise RuntimeError("이미지·영상 생성이 끝난 뒤 샷 계획을 다시 요청해 주세요.")
    if busy and allow_cpu_beside_queue:
        return
    model_management.unload_all_models()
    model_management.soft_empty_cache()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


async def edit_events(instruction, current_text, *, session_id, allow_local_fallback=False, queued_prompt_id=None,
                      structured_output=False, n_gpu_layers=None, media_type="video", target="MiniMax H3",
                      writing_style="faithful"):
    """Run a workflow-owned edit before generation using the existing connection and lock."""
    global active_turn, active_session
    if turn_lock.locked():
        raise RuntimeError("다른 인터뷰가 진행 중입니다. 완료 후 다시 시도해 주세요.")
    remote_settings = gemma_remote.settings()
    remote = bool(remote_settings)
    names = model_names()
    model = gemma_remote.MODEL_NAME
    if model not in names:
        raise RuntimeError("기존 Gemma 4 모델을 찾을 수 없습니다. Gemma 연결과 설치 모델을 확인해 주세요.")
    if not isinstance(instruction, str) or not instruction.strip() or not isinstance(current_text, str) or not current_text.strip():
        raise ValueError("수정 요청과 현재 초안이 필요합니다.")
    if media_type not in ("image", "video"):
        raise ValueError("이미지 또는 영상 모드를 선택해 주세요.")
    style = "enriched" if writing_style == "enriched" else "faithful"
    async with turn_lock:
        active_turn, active_session = asyncio.current_task(), session_id
        try:
            if remote and allow_local_fallback:
                try:
                    await gemma_remote.async_status(remote_settings)
                except (gemma_remote.RemoteUnavailable, ClientConnectionError, TimeoutError, OSError):
                    remote = False
            while True:
                if not remote:
                    if remote_settings and not (MODEL_DIR / model).is_file():
                        raise RuntimeError("기존 Gemma 4 로컬 모델을 찾을 수 없습니다. 설치 모델을 확인해 주세요.")
                    # Drop any resident GPU Gemma before a CPU-only phone write.
                    if n_gpu_layers == 0:
                        await runtime.close()
                    prepare_local_edit(queued_prompt_id, allow_cpu_beside_queue=(n_gpu_layers == 0))
                    if remote_settings:
                        print("[Gemma Interview] Mac unavailable; using Windows local Gemma4 for this request.")
                config = validate_turn({
                    "model": model, "target": target, "media_type": media_type,
                    "session_id": session_id, "n_cpu_moe": 12, "release_after": not remote,
                    "history": [{"role": "user", "content": instruction}],
                    "draft": {"interview_mode": "edit", "writing_style": style, "positive_prompt": current_text,
                              "prompt_preset": "none"},
                    "task": "interview", "reference": None,
                })
                if n_gpu_layers is not None:
                    config["n_gpu_layers"] = n_gpu_layers
                if structured_output:
                    config["draft"]["_workflow_structured_output"] = True
                    config["structured_output_rules"] = WORKFLOW_STRUCTURED_OUTPUT_RULES
                stream_started = False
                try:
                    stream = runtime.events(config, session_id) if remote else runtime.events(config, session_id, force_local=True)
                    async with aclosing(stream) as events:
                        async for event in events:
                            stream_started = True
                            yield event
                    break
                except (gemma_remote.RemoteUnavailable, ClientConnectionError, ClientPayloadError, TimeoutError, OSError):
                    if not allow_local_fallback or not remote or stream_started:
                        raise
                    remote = False
        finally:
            try:
                if not remote:
                    await runtime.close(session_id)
            finally:
                active_turn = None
                active_session = None


@PromptServer.instance.routes.post("/gemma_interview/turn")
async def turn(request):
    global active_turn, active_session
    require_same_origin(request)
    if turn_lock.locked():
        return web.json_response({"error": "다른 인터뷰가 진행 중입니다. 완료 후 다시 보내 주세요."}, status=409)
    if not gemma_remote.settings() and PromptServer.instance.prompt_queue.get_tasks_remaining():
        return web.json_response({"error": "생성 대기열이 비워진 뒤 인터뷰를 보내 주세요. GPU 메모리를 함께 사용합니다."}, status=409)
    try:
        body = await request.read()
        if len(body) > 256_000:
            raise ValueError("대화가 너무 깁니다. 세션을 내보내고 새 인터뷰를 시작해 주세요.")
        config = validate_turn(json.loads(body))
    except (ValueError, TypeError, OSError) as error:
        return web.json_response({"error": str(error)}, status=400)

    if turn_lock.locked() or (not gemma_remote.settings() and PromptServer.instance.prompt_queue.get_tasks_remaining()):
        return web.json_response({"error": "다른 작업이 시작되었습니다. 완료 후 다시 보내 주세요."}, status=409)
    async with turn_lock:
        response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson; charset=utf-8", "Cache-Control": "no-store"})
        await response.prepare(request)
        active_turn = asyncio.current_task()
        active_session = config["session_id"]
        async def send(event):
            if event.get("type") == "result":
                legacy_remote = bool(gemma_remote.settings()) and event["result"].get("interview_protocol") != 2
                event["result"] = apply_detail_interview(event["result"], config["draft"], config.get("media_type", "video"), remote=legacy_remote)
                event["result"] = remove_format_questions(event["result"])
                if gemma_remote.settings() and config.get("media_type") == "video":
                    event["result"] = apply_camera_requirement(event["result"], config["history"], config["draft"])
                event["result"]["applied_writing_style"] = "enriched" if config["draft"].get("writing_style") == "enriched" else "faithful"
                event["result"]["applied_prompt_preset"] = effective_preset(config["draft"], config.get("target", ""), config.get("media_type", "video"))
            if event.get("type") == "result" and config["draft"].get("interview_mode") == "edit":
                event["result"] = finish_edit(event["result"], config["draft"])
            await response.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
        async def watch_connection(serving_task):
            try:
                while True:
                    await asyncio.sleep(1)
                    if request.transport is None or request.transport.is_closing():
                        serving_task.cancel()
                        return
                    await send({"type": "ping"})
            except (ConnectionError, RuntimeError):
                serving_task.cancel()
        heartbeat = asyncio.create_task(watch_connection(active_turn))
        try:
            final = None
            async with aclosing(runtime.events(config, config["session_id"])) as events:
                async for event in events:
                    if event.get("type") == "result":
                        final = event
                        break
                    await send(event)
            if final is not None:
                repair = choice_repair(config, final["result"])
                if repair:
                    await send({"type": "status", "message": "누락된 구도·표정 등 필수 선택지를 함께 정리하고 있습니다…"})
                    try:
                        async with asyncio.timeout(90):
                            async with aclosing(runtime.events(repair, config["session_id"])) as events:
                                async for extra in events:
                                    if extra.get("type") == "result":
                                        normalize_detail_cards(extra["result"], config["draft"])
                                        additions = [card for card in extra["result"].get("choices", []) if card["field"] in repair["repair_fields"] and len(card.get("options", [])) >= 2]
                                        replaced = {card["field"] for card in additions}
                                        final["result"]["choices"] = [card for card in final["result"].get("choices", []) if card["field"] not in replaced] + additions
                                    elif extra.get("type") in ("status", "memory", "ping"):
                                        await send(extra)
                    except (TimeoutError, OSError, RuntimeError):
                        await send({"type": "status", "message": "확인된 초안과 생성된 선택지를 유지합니다. 남은 항목은 직접 답할 수 있습니다."})
                await send(final)
        except TimeoutError:
            await send({"type": "error", "message": "15분 응답 제한을 넘었습니다. 요청을 짧게 나누어 다시 보내 주세요."})
        except (ConnectionError, asyncio.CancelledError):
            await runtime.close()
        except (OSError, RuntimeError) as error:
            await send({"type": "error", "message": f"Gemma 실행 실패: {error}"})
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat
            active_turn = None
            active_session = None
        return response


class GemmaInterviewExtension(ComfyExtension):
    async def get_node_list(self):
        return [GemmaInterviewPrompt]


async def comfy_entrypoint():
    return GemmaInterviewExtension()
