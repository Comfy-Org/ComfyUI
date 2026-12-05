"""Serve JSON-lines turns while retaining the same GGUF between answers."""
import json
import sys

from llama_cpp import Llama

from interview import EmptyPromptError, apply_camera_requirement, build_messages, partial_prompt, response_format, validate_result
from reference import ROLES, analysis_messages, analysis_format, attach_image, parse_analysis, reference_context


VISION_BATCH_TOKENS = 1024


def emit(event):
    print("GEMMA_EVENT " + json.dumps(event, ensure_ascii=False), flush=True)


def generate_result(model, messages, media_type, choice_mode, edit_mode=False):
    for attempt in range(2):
        raw = ""
        previous = None
        finish_reason = None
        for chunk in model.create_chat_completion(
            messages=messages, stream=True,
            max_tokens=3000 if choice_mode or edit_mode else 1800, temperature=0.35 if attempt == 0 and not edit_mode else 0.0,
            top_p=0.9, repeat_penalty=1.0 if edit_mode else 1.05, response_format=response_format(media_type),
            reasoning_budget=0,
        ):
            choice = chunk["choices"][0]
            raw += choice.get("delta", {}).get("content") or ""
            finish_reason = choice.get("finish_reason") or finish_reason
            prompt = partial_prompt(raw)
            if prompt and prompt.strip() and prompt != previous:
                emit({"type": "draft", "positive_prompt": prompt})
                previous = prompt
        if finish_reason == "length":
            raise ValueError("Gemma 응답이 길이 제한에 도달했습니다. 요청을 짧게 나누어 다시 보내 주세요.")
        try:
            return validate_result(raw, media_type)
        except EmptyPromptError:
            if attempt:
                raise EmptyPromptError("Gemma가 재작성 후에도 빈 초안을 반환했습니다. 입력 내용과 이전 초안은 보존했습니다. 장면 설명을 포함해 다시 보내 주세요.") from None
            emit({"type": "status", "message": "빈 초안이 감지되어, 같은 모델로 입력 내용을 다시 반영하고 있습니다…"})
            messages = [{"role": "system", "content": messages[0]["content"] +
                         "\nOUTPUT REPAIR: The previous response left positive_prompt empty. "
                         "Write a NON-EMPTY complete English prompt from the confirmed user content now. "
                         "Do not wait for optional choices. Preserve corrections and manual edits. "
                         "If unchanged, repeat the current draft in full. Return the entire required JSON object."}] + messages[1:]


def analyze_reference(model, reference):
    emit({"type": "status", "message": "Gemma가 첨부 이미지의 인물·배경·구도·조명을 실제로 분석하고 있습니다…"})
    response = model.create_chat_completion(
        messages=analysis_messages(reference), stream=False, max_tokens=1800,
        temperature=0.15, response_format=analysis_format(), reasoning_budget=0,
    )
    choice = response["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("이미지 분석이 길이 제한에 도달했습니다. 이미지 분석을 다시 눌러 주세요.")
    return parse_analysis(choice["message"].get("content") or "")


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    model = None
    model_key = None
    try:
        for line in sys.stdin:
            try:
                config = json.loads(line)
                reference = config.get("reference")
                projector = reference["mmproj_path"] if reference else ""
                n_gpu_layers = config.get("n_gpu_layers", -1)
                if type(n_gpu_layers) is not int or n_gpu_layers < -1:
                    n_gpu_layers = -1
                key = (config["model_path"], config["n_cpu_moe"], projector, n_gpu_layers)
                reused = model is not None and key == model_key
                if not reused:
                    if model is not None:
                        model.close()
                        model = None
                    emit({"type": "status", "message": "Gemma 4 이미지 인식 모델과 mmproj를 불러오고 있습니다…" if reference else "Gemma 4 모델을 불러오고 있습니다…"})
                    handler = None
                    batch_size = VISION_BATCH_TOKENS if reference else 512
                    if reference:
                        from llama_cpp.llama_chat_format import Gemma4ChatHandler
                        handler = Gemma4ChatHandler(
                            mmproj_path=projector, enable_thinking=False, use_gpu=n_gpu_layers != 0,
                            image_max_tokens=VISION_BATCH_TOKENS, batch_max_tokens=batch_size, verbose=False,
                        )
                    model = Llama(
                        # Non-causal image chunks must fit in one physical microbatch.
                        model_path=config["model_path"], n_ctx=8192, n_batch=batch_size,
                        n_ubatch=batch_size if reference else 256,
                        n_gpu_layers=n_gpu_layers, n_cpu_moe=config["n_cpu_moe"], n_threads=8,
                        use_mmap=True, verbose=False, chat_handler=handler,
                    )
                    model_key = key
                emit({"type": "memory", "loaded": True, "reused": reused})
                if config.get("task") == "reference_analysis":
                    if reference and "images" in reference:
                        analyses = {}
                        for role, slot in reference["images"].items():
                            emit({"type": "status", "message": f"{ROLES[role]} 이미지를 분석하고 있습니다 ({len(analyses) + 1}/{len(reference['images'])})…"})
                            analyses[role] = slot["analysis"] or analyze_reference(model, slot)
                        emit({"type": "reference_result", "analyses": analyses})
                        continue
                    analysis = analyze_reference(model, reference)
                    emit({"type": "reference_result", "analysis": analysis})
                    continue
                media_type = config.get("media_type", "video")
                draft = dict(config["draft"])
                if reference:
                    draft["reference"] = reference_context(reference)
                messages = build_messages(config["history"], draft, config["target"], media_type)
                if reference and "images" not in reference:
                    messages = attach_image(messages, reference)
                emit({"type": "status", "message": "유지 중인 모델로 답변을 작성하고 있습니다…" if reused else "답변을 반영하고 다음 질문을 정리하고 있습니다…"})
                result = generate_result(model, messages, media_type, config["draft"].get("interview_mode") == "choices", config["draft"].get("interview_mode") == "edit")
                if media_type == "video":
                    result = apply_camera_requirement(result, config["history"], draft, config.get("release_after", False))
                result["applied_writing_style"] = "enriched" if config["draft"].get("writing_style") == "enriched" else "faithful"
                if config["draft"].get("interview_mode") == "choices":
                    result["questions"] = []
                if config.get("release_after", False):
                    result.update(choices=[], questions=[], missing=[])
                    model.close()
                    model = None
                    model_key = None
                    emit({"type": "memory", "loaded": False, "reused": False})
                emit({"type": "result", "result": result})
            except Exception as error:
                if model is not None:
                    model.close()
                    model = None
                model_key = None
                emit({"type": "memory", "loaded": False, "reused": False})
                emit({"type": "error", "message": str(error)})
    finally:
        if model is not None:
            model.close()


if __name__ == "__main__":
    main()
