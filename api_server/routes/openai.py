"""Native ComfyUI OpenAI-compatible LLM/VLM API routes (opt-in via ``--enable-openai-api``).

Exposes:
- ``GET  /v1/health``
- ``GET  /v1/models``
- ``POST /v1/chat/completions`` (text, ``image_url``, ``tools``/``tool_calls``/``tool_choice``,
  ``<think>`` reasoning separation, opt-in ``continue_final_message`` / ``prefill_thinking``,
  pinned root + multi-turn ``HybridPrefixCache``, native MTP speculative decoding,
  continuous batched decode, SSE streaming)
- ``POST /v1/completions`` (streaming and non-streaming raw completions)

Integrates directly with ComfyUI's ``model_management`` lifecycle:
- Loads checkpoints through ``comfy.sd.load_clip`` (``ModelPatcher``).
- Cooperatively yields GPU access to active ComfyUI ``/prompt`` workflows.
- Registers a ``model_management.free_memory`` eviction hook that immediately clears in-VRAM
  prefix caches, vision embedding caches, batched decode KV pools, and captured CUDA Graphs
  whenever ComfyUI reclaims VRAM for downstream diffusion/video models.
- Provides an opt-in NVTX + ``cudaProfilerApi`` hot-trace hook (``extra_body: {"nvtx_trace": true}``)
  for deterministic steady-state profiling with Nsight Systems.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import concurrent.futures
import contextlib
import glob
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import math
from pathlib import Path
import os
import random
import re
import shutil
import socket
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from aiohttp import web
from PIL import Image

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.sd
import folder_paths
from comfy.cli_args import args
from comfy.text_encoders import qwen_vl
from comfy.text_encoders.bpe_tokenizer import _bytes_to_unicode
from comfy.text_encoders.llama import (
    FixedKVCache,
    KVCacheModel,
    apply_penalty,
    generate_dtype,
    penalty_active,
    validate_repetition_penalty,
)
from comfy.text_encoders.qwen4 import (
    PLEState,
    QSAKVCache,
    Qwen4,
    Qwen4LinearKV,
    Qwen4MTPHead,
    VALID_REASONING_EFFORTS,
    attach_qwen4_execution_counters,
)

logger = logging.getLogger(__name__)

PREFILL_CHUNK_SIZE = 2048
VISION_CACHE_SLOTS = 24
MAX_IMAGE_BYTES = 25 * 1024 * 1024
DEFAULT_ROOT_PREFIX_SLOTS = 4
DEFAULT_MAX_BATCH_SIZE = 16
DEFAULT_BATCH_KV_CAP = 8192
BATCH_COALESCE_MS = 3.0
ALL_BATCH_BUCKETS: tuple[int, ...] = (2, 4, 8, 16, 24, 32)
MIN_BATCH_FREE_VRAM_RESERVE_BYTES = 2 * 1024**3
MTP_BREAKEVEN_TAU: dict[int, float] = {1: 1.55, 2: 1.90, 3: 2.25, 4: 2.55}
WORKFLOW_WAIT_TIMEOUT_S = 30.0
WORKFLOW_POLL_INTERVAL_S = 0.05


# ---------------------------------------------------------------------------
# Structured API Error
# ---------------------------------------------------------------------------
class OpenAIAPIError(Exception):
    def __init__(
        self,
        status: int,
        message: str,
        *,
        err_type: str = "invalid_request_error",
        code: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)
        self.err_type = err_type
        self.code = code

    def to_response(self) -> web.Response:
        body: dict[str, Any] = {
            "error": {
                "message": self.message,
                "type": self.err_type,
                "param": None,
                "code": self.code,
            }
        }
        return web.json_response(body, status=self.status)


# ---------------------------------------------------------------------------
# Deterministic Hot-Trace NVTX + cudaProfilerApi Hook
# ---------------------------------------------------------------------------
class HotTraceContext:
    """Wraps prefill, prefix-restore, and steady-state decode in NVTX ranges.

    When ``cuda_profiler_range`` is enabled on a CUDA device, brackets ONLY the hot
    steady-state decode window with ``cudaProfilerStart()`` / ``cudaProfilerStop()``
    (skipping model load, warmup, and prefill) so ``nsys profile --capture-range=cudaProfilerApi``
    captures a deterministic, zero-noise trace on demand.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        cuda_profiler_range: Optional[bool] = None,
        device: Optional[torch.device] = None,
        nvtx_push: Optional[Callable[[str], None]] = None,
        nvtx_pop: Optional[Callable[[], None]] = None,
        profiler_start: Optional[Callable[[], None]] = None,
        profiler_stop: Optional[Callable[[], None]] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.cuda_profiler_range = self.enabled if cuda_profiler_range is None else bool(cuda_profiler_range)
        self.device = device
        self._nvtx_push = nvtx_push
        self._nvtx_pop = nvtx_pop
        self._profiler_start = profiler_start
        self._profiler_stop = profiler_stop
        self._is_cuda = (
            device is not None
            and getattr(device, "type", None) == "cuda"
            and torch.cuda.is_available()
        )
        self._profiler_active = False

    def bind_device(self, device: Optional[torch.device]) -> None:
        self.device = device
        self._is_cuda = (
            device is not None
            and getattr(device, "type", None) == "cuda"
            and torch.cuda.is_available()
        )

    def push(self, name: str) -> None:
        if not self.enabled:
            return
        if self._nvtx_push is not None:
            self._nvtx_push(name)
        elif self._is_cuda:
            torch.cuda.nvtx.range_push(name)

    def pop(self) -> None:
        if not self.enabled:
            return
        if self._nvtx_pop is not None:
            self._nvtx_pop()
        elif self._is_cuda:
            torch.cuda.nvtx.range_pop()

    @contextlib.contextmanager
    def range(self, name: str):
        if not self.enabled:
            yield
            return
        self.push(name)
        try:
            yield
        finally:
            self.pop()

    @contextlib.contextmanager
    def hot_decode_window(self):
        if not self.enabled:
            yield
            return
        self.push("openai.decode_total")
        started = False
        try:
            if self.cuda_profiler_range:
                if self._profiler_start is not None:
                    self._profiler_start()
                    started = True
                elif self._is_cuda:
                    torch.cuda.synchronize(self.device)
                    cudart = torch.cuda.cudart()
                    if cudart is not None:
                        cudart.cudaProfilerStart()
                        started = True
            self._profiler_active = started
            yield
        finally:
            if started:
                try:
                    if self._profiler_stop is not None:
                        self._profiler_stop()
                    elif self._is_cuda:
                        torch.cuda.synchronize(self.device)
                        cudart = torch.cuda.cudart()
                        if cudart is not None:
                            cudart.cudaProfilerStop()
                finally:
                    self._profiler_active = False
            self.pop()


# ---------------------------------------------------------------------------
# Safe-by-Default Multimodal Image Loader (data: URI + opt-in SSRF-guarded HTTP(S))
# ---------------------------------------------------------------------------
@dataclass
class LoadedImage:
    tensor: torch.Tensor
    sha256: str


def _is_disallowed_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_remote_url_ssrf(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise OpenAIAPIError(400, f"Unsupported image_url scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise OpenAIAPIError(400, "Missing hostname in image_url.")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise OpenAIAPIError(400, f"Failed to resolve image_url host {host!r}: {exc}") from exc
    if not infos:
        raise OpenAIAPIError(400, f"No addresses resolved for image_url host {host!r}.")
    for _, _, _, _, sockaddr in infos:
        ip_str = sockaddr[0]
        if _is_disallowed_ip(ip_str):
            raise OpenAIAPIError(400, f"Remote image_url resolves to a disallowed non-public address ({ip_str}).")


class _SSRFGuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_remote_url_ssrf(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def load_image_with_hash(url: str, *, allow_remote_images: bool = False) -> LoadedImage:
    if url.startswith("data:"):
        header, sep, payload = url.partition(",")
        if not sep:
            raise OpenAIAPIError(400, "Malformed data URI in image_url.")
        if ";base64" in header:
            try:
                raw = base64.b64decode(payload, validate=False)
            except Exception as exc:
                raise OpenAIAPIError(400, f"Invalid base64 image data: {exc}") from exc
        else:
            raw = urllib.parse.unquote_to_bytes(payload)
        if len(raw) > MAX_IMAGE_BYTES:
            raise OpenAIAPIError(400, f"Image exceeds {MAX_IMAGE_BYTES} byte limit.")
    elif url.startswith("http://") or url.startswith("https://"):
        if not allow_remote_images:
            raise OpenAIAPIError(
                400,
                "Remote HTTP(S) image_url fetching is disabled by default. "
                "Use a base64 data: URI or set COMFY_OPENAI_ALLOW_REMOTE_IMAGES=1 to opt in.",
            )
        _validate_remote_url_ssrf(url)
        opener = urllib.request.build_opener(_SSRFGuardedRedirectHandler())
        req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-OpenAI-API/1.0"})
        try:
            with opener.open(req, timeout=15) as resp:
                raw = resp.read(MAX_IMAGE_BYTES + 1)
        except OpenAIAPIError:
            raise
        except Exception as exc:
            raise OpenAIAPIError(400, f"Failed to fetch remote image_url: {exc}") from exc
        if len(raw) > MAX_IMAGE_BYTES:
            raise OpenAIAPIError(400, f"Remote image exceeds {MAX_IMAGE_BYTES} byte limit.")
    else:
        raise OpenAIAPIError(400, f"Unsupported image_url scheme: {url[:32]!r}")

    digest = hashlib.sha256(raw).hexdigest()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise OpenAIAPIError(400, f"Failed to decode image payload: {exc}") from exc
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0).contiguous()
    return LoadedImage(tensor=tensor, sha256=digest)


# ---------------------------------------------------------------------------
# Official Qwen4 Append-Only Chat & Tool Template Renderer
# ---------------------------------------------------------------------------
_EFFORT_ALIASES: dict[str, str] = {
    "none": "off",
    "false": "off",
    "disabled": "off",
    "minimal": "low",
    "medium": "high",
    "mid": "high",
}


def resolve_effort(
    enable_thinking: Optional[bool],
    reasoning_effort: Optional[str],
    reasoning_obj: Optional[dict[str, Any]] = None,
) -> str:
    if isinstance(reasoning_obj, dict):
        if enable_thinking is None and "enabled" in reasoning_obj:
            enable_thinking = bool(reasoning_obj["enabled"])
        if reasoning_effort is None and isinstance(reasoning_obj.get("effort"), str):
            reasoning_effort = reasoning_obj["effort"]
        if enable_thinking is None and reasoning_effort is None and reasoning_obj.get("max_tokens") is not None:
            mt = int(reasoning_obj["max_tokens"])
            enable_thinking = mt > 0
            if mt > 0:
                reasoning_effort = "low" if mt <= 1600 else "high"

    if reasoning_effort is not None and reasoning_effort != "default":
        raw_eff = str(reasoning_effort).strip().lower()
        eff = _EFFORT_ALIASES.get(raw_eff, raw_eff)
        if eff not in VALID_REASONING_EFFORTS:
            raise OpenAIAPIError(
                400,
                f"Unsupported reasoning_effort={reasoning_effort!r}; expected one of {VALID_REASONING_EFFORTS}",
            )
        if enable_thinking is True and eff == "off":
            raise OpenAIAPIError(
                400,
                "Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.",
            )
        if enable_thinking is False and eff != "off":
            raise OpenAIAPIError(
                400,
                f"Conflicting thinking settings: enable_thinking=false with reasoning_effort={eff}.",
            )
        return eff
    if enable_thinking:
        return "high"
    return "off"


def _normalize_tool_spec(tool: Any) -> dict[str, Any]:
    if not isinstance(tool, dict):
        raise OpenAIAPIError(400, f"Unexpected tool spec: {tool!r}")
    if tool.get("type") == "function" and "function" in tool:
        return tool
    if "function" in tool:
        return {"type": "function", "function": tool["function"]}
    return {"type": "function", "function": tool}


def render_tools_block(tools: list[Any]) -> str:
    lines = [
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n"
    ]
    for tool in tools:
        spec = _normalize_tool_spec(tool)
        lines.append(json.dumps(spec, ensure_ascii=False) + "\n")
    lines.append(
        "</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    return "".join(lines)


def render_tool_calls_xml(tool_calls: list[Any]) -> str:
    out: list[str] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = str(fn.get("name", ""))
            raw_args = fn.get("arguments")
        else:
            name = str(tc.get("name", ""))
            raw_args = tc.get("arguments")

        args_dict: Optional[dict[str, Any]] = None
        if isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str) and raw_args.strip():
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    args_dict = parsed
            except Exception:
                args_dict = {"_raw": raw_args}

        out.append(f"<tool_call>\n<function={name}>\n")
        if args_dict:
            for k, v in args_dict.items():
                k_str = k if isinstance(k, str) else json.dumps(k, ensure_ascii=False)
                v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                out.append(f"<parameter={k_str}>\n{v_str}\n</parameter>\n")
        out.append("</function>\n</tool_call>")
    return "".join(out)


def _render_content_and_collect_images(
    content: Any,
    images: list[LoadedImage],
    *,
    allow_remote_images: bool = False,
) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if not isinstance(item, dict):
                parts.append(str(item))
                continue
            itype = item.get("type", "")
            if itype in ("text", "input_text"):
                parts.append(str(item.get("text", "") or ""))
            elif itype in ("image", "image_url", "input_image"):
                img_obj = item.get("image_url", item.get("url", item.get("image", "")))
                url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj)
                if not url:
                    raise OpenAIAPIError(400, "Empty image_url in message content.")
                images.append(load_image_with_hash(url, allow_remote_images=allow_remote_images))
                parts.append("<|vision_start|><|image_pad|><|vision_end|>")
            else:
                if "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
        return "".join(parts)
    return json.dumps(content, ensure_ascii=False)


def _reorder_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order consecutive text-only tool results by matching assistant tool_call_id order."""
    out: list[dict[str, Any]] = []
    call_ids: list[str] = []
    pending: list[tuple[Optional[int], dict[str, Any]]] = []
    unresolved = False

    def flush() -> None:
        nonlocal pending, unresolved
        if not pending:
            return
        if not unresolved:
            pending.sort(key=lambda item: item[0] if item[0] is not None else 10**9)
        for _, m in pending:
            out.append(m)
        pending = []
        unresolved = False

    for msg in messages:
        if str(msg.get("role", "")).lower() != "tool":
            flush()
            if str(msg.get("role", "")).lower() == "assistant":
                call_ids = []
                for c in msg.get("tool_calls") or []:
                    if isinstance(c, dict) and c.get("id") is not None:
                        call_ids.append(str(c["id"]))
            out.append(msg)
        else:
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, str) and (not isinstance(part, dict) or part.get("type") != "text"):
                        unresolved = True
            elif content is not None and not isinstance(content, str):
                unresolved = True
            cid = msg.get("tool_call_id")
            pos: Optional[int] = None
            if cid is not None:
                cid_s = str(cid)
                for idx, call_id in enumerate(call_ids):
                    if call_id == cid_s:
                        pos = idx
                        break
            if pos is None:
                unresolved = True
            pending.append((pos, msg))
    flush()
    return out


def build_chat_prompt(
    messages: list[dict[str, Any]],
    *,
    effort: str,
    tools: Optional[list[Any]] = None,
    preserve_thinking: bool = True,
    forced_function_name: Optional[str] = None,
    allow_remote_images: bool = False,
    continue_final_message: bool = False,
    prefill_thinking: Optional[str] = None,
) -> tuple[str, list[LoadedImage], bool, str]:
    """Render official Qwen4 append-only chat template.

    Keeping ``# Tools`` in the initial system block guarantees append-only prefix stability
    even when ``tool_choice`` switches to ``"none"`` mid-conversation.

    Optional prefill controls (mutually exclusive):
    - ``continue_final_message=True``: requires ``messages[-1]["role"] == "assistant"`` and
      omits the trailing ``<|im_end|>\\n`` and new assistant turn header so generation
      continues directly from the trailing assistant message's exact text. Returns
      ``opens_thinking=True`` iff the trailing assistant text contains an unclosed ``<think>``.
    - ``prefill_thinking=<str>``: renders the normal prompt ending with
      ``<|im_start|>assistant\\n`` and appends ``<think>\\n{prefill_thinking}\\n</think>\\n``
      (``<think></think>`` when empty) before tokenization, leaving everything up to
      ``<|im_start|>assistant\\n`` compatible with the KV prefix cache. Returns
      ``opens_thinking=False`` so generated tokens are parsed strictly as post-thinking
      content / tool calls (following OpenAI/vLLM prefill conventions, prompt-prefilled
      thinking text is not echoed back into generated ``reasoning_content``).
    """
    if prefill_thinking is not None and not isinstance(prefill_thinking, str):
        raise OpenAIAPIError(400, "'prefill_thinking' must be a string.")
    if continue_final_message and prefill_thinking is not None:
        raise OpenAIAPIError(
            400,
            "'continue_final_message' and 'prefill_thinking' are mutually exclusive.",
        )

    ordered = _reorder_tool_messages(messages)
    if continue_final_message:
        if not ordered or str(ordered[-1].get("role", "")).lower() != "assistant":
            raise OpenAIAPIError(
                400,
                "'continue_final_message=true' requires the final message to have role 'assistant'.",
            )

    images: list[LoadedImage] = []

    last_user_idx = -1
    if not preserve_thinking:
        for i, m in enumerate(ordered):
            if str(m.get("role", "")).lower() == "user":
                last_user_idx = i

    chunks: list[str] = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        chunks.append("\n\n" + render_tools_block(tools))
    chunks.append("<|im_end|>\n")

    final_assistant_text = ""
    last_idx = len(ordered) - 1
    for i, msg in enumerate(ordered):
        raw_role = str(msg.get("role", "user")).lower()
        role = "system" if raw_role == "developer" else raw_role

        if role in ("system", "user"):
            body = _render_content_and_collect_images(
                msg.get("content"), images, allow_remote_images=allow_remote_images
            )
            chunks.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        elif role == "assistant":
            if continue_final_message and i == last_idx:
                raw_content = _render_content_and_collect_images(
                    msg.get("content"), images, allow_remote_images=allow_remote_images
                )
                tc_xml = render_tool_calls_xml(msg.get("tool_calls") or []) if msg.get("tool_calls") else ""
                has_reasoning = (
                    ("reasoning_content" in msg and msg["reasoning_content"] is not None)
                    or ("reasoning" in msg and msg["reasoning"] is not None)
                )
                if has_reasoning:
                    raw_reasoning = (
                        str(msg["reasoning_content"])
                        if ("reasoning_content" in msg and msg["reasoning_content"] is not None)
                        else str(msg["reasoning"])
                    )
                    if msg.get("content") is None and not tc_xml:
                        final_assistant_text = f"<think>{raw_reasoning}"
                    else:
                        final_assistant_text = f"<think>{raw_reasoning}</think>{raw_content}{tc_xml}"
                else:
                    final_assistant_text = f"{raw_content}{tc_xml}"
                chunks.append(f"<|im_start|>assistant\n{final_assistant_text}")
                continue
            if not preserve_thinking and i < last_user_idx:
                reasoning = ""
            elif "reasoning_content" in msg and msg["reasoning_content"] is not None:
                reasoning = str(msg["reasoning_content"]).strip()
            elif "reasoning" in msg and msg["reasoning"] is not None:
                reasoning = str(msg["reasoning"]).strip()
            else:
                reasoning = ""
            content_body = _render_content_and_collect_images(
                msg.get("content"), images, allow_remote_images=allow_remote_images
            ).strip()
            tc_xml = render_tool_calls_xml(msg.get("tool_calls") or []) if msg.get("tool_calls") else ""
            chunks.append(f"<|im_start|>assistant\n<think>{reasoning}</think>{content_body}{tc_xml}<|im_end|>\n")
        elif role == "tool":
            body = _render_content_and_collect_images(
                msg.get("content"), images, allow_remote_images=allow_remote_images
            )
            chunks.append(f"<|im_start|>tool\n{body}\n<|im_end|>\n")
        else:
            raise OpenAIAPIError(400, f"Unexpected message role {raw_role!r}.")

    if continue_final_message:
        last_open_think = final_assistant_text.rfind("<think>")
        last_close_think = final_assistant_text.rfind("</think>")
        opens_thinking = last_open_think != -1 and last_open_think > last_close_think
        return "".join(chunks), images, opens_thinking, ""

    if prefill_thinking is not None:
        opens_thinking = False
        think_prefix = "<think></think>" if prefill_thinking == "" else f"<think>\n{prefill_thinking}\n</think>\n"
    else:
        opens_thinking = effort != "off"
        think_prefix = "<think>" if opens_thinking else "<think></think>"
    assistant_prefill = ""
    if forced_function_name and not opens_thinking:
        assistant_prefill = f"<tool_call>\n<function={forced_function_name}>\n"
    chunks.append(f"<|im_start|>assistant\n{think_prefix}{assistant_prefill}")
    return "".join(chunks), images, opens_thinking, assistant_prefill


def compute_root_prefix_text(
    messages: list[dict[str, Any]],
    *,
    effort: str,
    tools: Optional[list[Any]] = None,
    allow_remote_images: bool = False,
) -> str:
    """Return the exact leading ``[effort + # Tools + leading system messages]`` prefix text.

    Strictly stops before the first non-system message (and returns ``""`` if no tools or
    leading system messages are present, or if any leading system message contains images).
    Used to snapshot a pinned root ``HybridPrefixCache`` entry so Turn 1 of every new
    conversation reuses the shared system + tools KV/GDN state.
    """
    ordered = _reorder_tool_messages(messages)
    has_leading_system = any(
        str(m.get("role", "")).lower() in ("system", "developer")
        for m in ordered[:1]
    )
    if not tools and not has_leading_system:
        return ""

    chunks: list[str] = [f"<|im_start|>system\nReasoning effort is set to {effort}."]
    if tools:
        chunks.append("\n\n" + render_tools_block(tools))
    chunks.append("<|im_end|>\n")

    for msg in ordered:
        raw_role = str(msg.get("role", "user")).lower()
        role = "system" if raw_role == "developer" else raw_role
        if role != "system":
            break
        tmp_imgs: list[LoadedImage] = []
        body = _render_content_and_collect_images(
            msg.get("content"), tmp_imgs, allow_remote_images=allow_remote_images
        )
        if tmp_imgs:
            break
        chunks.append(f"<|im_start|>system\n{body}<|im_end|>\n")
    return "".join(chunks)


def _resolve_tool_choice(
    tools: Optional[list[Any]],
    tool_choice: Any,
) -> tuple[bool, bool, Optional[str]]:
    """Return ``(parse_tools, disallow_tool_call, forced_function_name)``."""
    if not tools:
        return False, False, None
    if tool_choice is None or tool_choice == "auto":
        return True, False, None
    if tool_choice == "none":
        return False, True, None
    if tool_choice == "required":
        return True, False, None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"]:
            return True, False, fn["name"]
        if isinstance(tool_choice.get("name"), str) and tool_choice["name"]:
            return True, False, tool_choice["name"]
    raise OpenAIAPIError(400, f"Unsupported tool_choice={tool_choice!r}.")


def build_tool_param_schemas(tools: Optional[list[Any]]) -> dict[str, dict[str, str]]:
    """Map ``function_name -> {param_name: json_schema_type}`` for typed XML coercion."""
    schemas: dict[str, dict[str, str]] = {}
    if not tools:
        return schemas
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        schemas.setdefault(name, {})
        params = fn.get("parameters")
        if not isinstance(params, dict):
            continue
        props = params.get("properties")
        if isinstance(props, dict):
            schemas[name] = {
                str(k): str(v.get("type", ""))
                for k, v in props.items()
                if isinstance(v, dict)
            }
    return schemas


def _coerce_param_value(raw_val: str, schema_type: Optional[str]) -> Any:
    val = raw_val
    if schema_type == "string":
        return val
    stripped = val.strip()
    if schema_type in ("integer", "number", "boolean", "array", "object"):
        try:
            return json.loads(stripped)
        except Exception:
            if schema_type == "integer":
                try:
                    return int(stripped)
                except Exception:
                    return val
            if schema_type == "number":
                try:
                    return float(stripped)
                except Exception:
                    return val
            if schema_type == "boolean":
                if stripped.lower() == "true":
                    return True
                if stripped.lower() == "false":
                    return False
            return val
    if stripped and (
        (stripped[0] == "{" and stripped[-1] == "}")
        or (stripped[0] == "[" and stripped[-1] == "]")
        or stripped in ("true", "false", "null")
    ):
        try:
            return json.loads(stripped)
        except Exception:
            pass
    return val


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_TAG_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)(?:</function>|$)", re.DOTALL)
_PARAM_TAG_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_single_tool_call_body(
    body: str,
    param_schemas: dict[str, dict[str, str]],
) -> Optional[dict[str, Any]]:
    s = body.strip()
    if not s:
        return None

    # Format 1: Native Qwen4 XML <function=name><parameter=k>v</parameter></function>
    fm = _FUNC_TAG_RE.search(s)
    if fm:
        fn_name = fm.group(1).strip()
        fn_body = fm.group(2)
        fn_schema = param_schemas.get(fn_name, {})
        args_out: dict[str, Any] = {}
        for pm in _PARAM_TAG_RE.finditer(fn_body):
            pname = pm.group(1).strip()
            pval = pm.group(2)
            args_out[pname] = _coerce_param_value(pval, fn_schema.get(pname))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args_out, ensure_ascii=False),
            },
        }

    # Format 2: JSON {"name": ..., "arguments": ...}
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and "name" in obj:
                fn_name = str(obj["name"])
                raw_args = obj.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args)
                        args_str = json.dumps(parsed, ensure_ascii=False)
                    except Exception:
                        args_str = raw_args
                else:
                    args_str = json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
                return {
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": args_str,
                    },
                }
        except Exception:
            pass

    return None


def extract_tool_calls(
    text: str,
    param_schemas: dict[str, dict[str, str]],
) -> tuple[str, list[dict[str, Any]]]:
    """Extract all ``<tool_call>...</tool_call>`` blocks from assistant text."""
    calls: list[dict[str, Any]] = []
    parts: list[str] = []
    pos = 0
    for m in _TOOL_CALL_BLOCK_RE.finditer(text):
        parts.append(text[pos : m.start()])
        parsed = parse_single_tool_call_body(m.group(1), param_schemas)
        if parsed is not None:
            calls.append(parsed)
        else:
            parts.append(m.group(0))
        pos = m.end()
    parts.append(text[pos:])
    remaining = "".join(parts).strip()
    return remaining, calls


# ---------------------------------------------------------------------------
# Incremental Streaming Parser (<think>, <tool_call>, and stop sequences)
# ---------------------------------------------------------------------------
class _TokenLogprobs:
    """Match target scores to the byte ranges released by the stream parser."""

    def __init__(self, tokenizer, top_k: int, prefill: str):
        self.tokenizer = tokenizer
        self.top_k = top_k
        self.offset = len(prefill.encode())
        self.pending = deque()
        self.content = []
        self.byte_decoder = {ch: b for b, ch in _bytes_to_unicode().items()}

    def _entry(self, tid, score):
        token = self.tokenizer.decode([tid], skip_special_tokens=False)
        data = token.encode()
        if "\ufffd" in token and hasattr(self.tokenizer, "convert_ids_to_tokens"):
            piece = self.tokenizer.convert_ids_to_tokens(tid)
            if piece and all(ch in self.byte_decoder for ch in piece):
                data = bytes(self.byte_decoder[ch] for ch in piece)
        return {"token": token, "logprob": score if math.isfinite(score) else -9999.0, "bytes": list(data)}

    def record(self, logits, token_id):
        scores = F.log_softmax(logits.reshape(-1).float(), dim=-1)
        values, ids = scores.topk(min(self.top_k, scores.numel()))
        selected, *top = torch.cat((scores[token_id:token_id + 1], values)).tolist()
        entry = self._entry(token_id, selected)
        entry["top_logprobs"] = [self._entry(i, v) for i, v in zip(ids.tolist(), top) if math.isfinite(v)]
        self.pending.append((self.offset, entry))
        self.offset += len(entry["bytes"])

    def take(self, start, end):
        entries = []
        while self.pending and self.pending[0][0] < end:
            offset, entry = self.pending.popleft()
            if offset >= start:
                entries.append(entry)
        self.content.extend(entries)
        return {"content": entries}


class IncrementalStreamParser:
    """Separates ``<think>`` reasoning, prose content, ``<tool_call>`` payloads, and stop sequences."""

    def __init__(
        self,
        *,
        started_in_thinking: bool,
        parse_thinking: bool = True,
        parse_tools: bool = False,
        param_schemas: Optional[dict[str, dict[str, str]]] = None,
        stop_seqs: Optional[list[str]] = None,
    ) -> None:
        self.in_thinking = bool(started_in_thinking) and bool(parse_thinking)
        self.parse_thinking = bool(parse_thinking)
        self.parse_tools = bool(parse_tools)
        self.param_schemas = param_schemas or {}
        self.stop_seqs = [s for s in (stop_seqs or []) if s]
        self.in_tool_call = False
        self.tool_buf = ""
        self.tool_index = 0
        self._consumed = 0
        self.stopped = False
        self.stop_matched: Optional[str] = None
        self.logprobs: Optional[_TokenLogprobs] = None
        self._byte_pos = self._char_pos = 0

    def _text_event(self, full_text, text, end):
        if self.in_thinking:
            return "reasoning_content", text
        if self.logprobs is None:
            return "content", text
        self._byte_pos += len(full_text[self._char_pos:end].encode())
        self._char_pos = end
        scores = self.logprobs.take(self._byte_pos - len(text.encode()), self._byte_pos)
        return "content_logprobs", (text, scores)

    @staticmethod
    def _safe_prefix_len(text: str, markers: list[str]) -> int:
        if not text:
            return 0
        hold = 0
        for mk in markers:
            max_k = min(len(text), len(mk) - 1)
            for k in range(max_k, 0, -1):
                if text.endswith(mk[:k]):
                    if k > hold:
                        hold = k
                    break
        return len(text) - hold

    def feed(self, full_text: str, *, final: bool = False) -> list[tuple[str, Any]]:
        if self.stopped:
            return []
        events: list[tuple[str, Any]] = []

        while True:
            rem = full_text[self._consumed :]
            if not rem:
                if final and self.in_tool_call and self.tool_buf:
                    parsed = parse_single_tool_call_body(self.tool_buf, self.param_schemas)
                    if parsed is not None:
                        tc_delta = {
                            "index": self.tool_index,
                            "id": parsed["id"],
                            "type": "function",
                            "function": {
                                "name": parsed["function"]["name"],
                                "arguments": parsed["function"]["arguments"],
                            },
                        }
                        self.tool_index += 1
                        events.append(("tool_call", tc_delta))
                    else:
                        events.append(self._text_event(full_text, f"<tool_call>{self.tool_buf}", self._consumed))
                    self.tool_buf = ""
                    self.in_tool_call = False
                break

            earliest_stop_idx = -1
            earliest_stop_str = ""
            for seq in self.stop_seqs:
                idx = rem.find(seq)
                if idx != -1 and (earliest_stop_idx == -1 or idx < earliest_stop_idx):
                    earliest_stop_idx = idx
                    earliest_stop_str = seq

            tag_idx = -1
            tag_str: Optional[str] = None
            if self.in_tool_call:
                idx = rem.find("</tool_call>")
                if idx != -1:
                    tag_idx, tag_str = idx, "</tool_call>"
            elif self.parse_thinking and self.in_thinking:
                idx = rem.find("</think>")
                if idx != -1:
                    tag_idx, tag_str = idx, "</think>"
            else:
                candidates: list[tuple[int, str]] = []
                if self.parse_thinking and self._consumed == 0 and rem.startswith("<think>"):
                    candidates.append((0, "<think>"))
                if self.parse_tools:
                    idx = rem.find("<tool_call>")
                    if idx != -1:
                        candidates.append((idx, "<tool_call>"))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    tag_idx, tag_str = candidates[0]

            if earliest_stop_idx != -1 and (tag_idx == -1 or earliest_stop_idx <= tag_idx):
                emit = rem[:earliest_stop_idx]
                if emit:
                    if self.in_tool_call:
                        self.tool_buf += emit
                    else:
                        events.append(self._text_event(full_text, emit, self._consumed + len(emit)))
                self._consumed += earliest_stop_idx + len(earliest_stop_str)
                self.stopped = True
                self.stop_matched = earliest_stop_str
                break

            if tag_idx != -1 and tag_str is not None:
                emit = rem[:tag_idx]
                if emit:
                    if self.in_tool_call:
                        self.tool_buf += emit
                    else:
                        events.append(self._text_event(full_text, emit, self._consumed + len(emit)))
                self._consumed += tag_idx + len(tag_str)
                if tag_str == "</think>":
                    self.in_thinking = False
                elif tag_str == "<think>":
                    self.in_thinking = True
                elif tag_str == "<tool_call>":
                    self.in_tool_call = True
                    self.tool_buf = ""
                elif tag_str == "</tool_call>":
                    self.in_tool_call = False
                    parsed = parse_single_tool_call_body(self.tool_buf, self.param_schemas)
                    if parsed is not None:
                        tc_delta = {
                            "index": self.tool_index,
                            "id": parsed["id"],
                            "type": "function",
                            "function": {
                                "name": parsed["function"]["name"],
                                "arguments": parsed["function"]["arguments"],
                            },
                        }
                        self.tool_index += 1
                        events.append(("tool_call", tc_delta))
                    else:
                        events.append(self._text_event(full_text, f"<tool_call>{self.tool_buf}</tool_call>", self._consumed))
                    self.tool_buf = ""
                continue

            if final:
                emit = rem
                self._consumed += len(rem)
                if self.in_tool_call:
                    self.tool_buf += emit
                    parsed = parse_single_tool_call_body(self.tool_buf, self.param_schemas)
                    if parsed is not None:
                        tc_delta = {
                            "index": self.tool_index,
                            "id": parsed["id"],
                            "type": "function",
                            "function": {
                                "name": parsed["function"]["name"],
                                "arguments": parsed["function"]["arguments"],
                            },
                        }
                        self.tool_index += 1
                        events.append(("tool_call", tc_delta))
                    elif self.tool_buf:
                        events.append(self._text_event(full_text, f"<tool_call>{self.tool_buf}", self._consumed))
                    self.tool_buf = ""
                    self.in_tool_call = False
                elif emit:
                    events.append(self._text_event(full_text, emit, self._consumed))
                break

            markers = list(self.stop_seqs)
            if self.in_tool_call:
                markers.append("</tool_call>")
            elif self.parse_thinking and self.in_thinking:
                markers.append("</think>")
            else:
                if self.parse_thinking and self._consumed == 0 and len(rem) < len("<think>"):
                    markers.append("<think>")
                if self.parse_tools:
                    markers.append("<tool_call>")

            safe_len = self._safe_prefix_len(rem, markers)
            if safe_len > 0:
                emit = rem[:safe_len]
                self._consumed += safe_len
                if self.in_tool_call:
                    self.tool_buf += emit
                else:
                    events.append(self._text_event(full_text, emit, self._consumed))
            break

        return events


# ---------------------------------------------------------------------------
# Opt-In Scoped <tool_call>...</tool_call> Grammar FSM
# ---------------------------------------------------------------------------
class GrammarVocabIndex:
    """Pre-indexed pure-ASCII token table for low-overhead scoped tool-call prefix masking."""

    def __init__(self, id_to_piece: dict[int, str], close_tool_call_id: Optional[int]) -> None:
        self.id_to_piece = id_to_piece
        self.close_tool_call_id = close_tool_call_id
        self.by_first_char: dict[str, list[tuple[int, str]]] = {}
        self.ws_prefixed_by_first_char: dict[str, list[tuple[int, str]]] = {}
        self.ws_ids: list[int] = []
        for tid, piece in id_to_piece.items():
            if not piece or len(piece) > 32:
                continue
            if all(ch in " \t\r\n" for ch in piece):
                self.ws_ids.append(tid)
                continue
            if all(32 <= ord(ch) <= 126 or ch in "\r\n\t" for ch in piece):
                self.by_first_char.setdefault(piece[0], []).append((tid, piece))
                if piece[0] in " \t\r\n":
                    stripped = piece.lstrip(" \t\r\n")
                    if stripped:
                        self.ws_prefixed_by_first_char.setdefault(stripped[0], []).append((tid, stripped))

    @classmethod
    def from_hf_tokenizer(cls, hf_tokenizer: Any, close_tool_call_id: Optional[int]) -> "GrammarVocabIndex":
        vocab = hf_tokenizer.get_vocab()
        tids = [int(tid) for tid in vocab.values()]
        id_to_piece: dict[int, str] = {}
        if hasattr(hf_tokenizer, "batch_decode"):
            try:
                pieces = hf_tokenizer.batch_decode([[tid] for tid in tids], skip_special_tokens=False)
                for tid, piece in zip(tids, pieces):
                    if piece:
                        id_to_piece[tid] = piece
                return cls(id_to_piece, close_tool_call_id)
            except Exception:
                id_to_piece.clear()
        for tid in tids:
            try:
                piece = hf_tokenizer.decode([tid], skip_special_tokens=False)
            except Exception:
                continue
            if piece:
                id_to_piece[tid] = piece
        return cls(id_to_piece, close_tool_call_id)

    def match_prefixes(
        self,
        targets: list[str],
        *,
        allow_leading_ws: bool = False,
        allow_trailing_nl: bool = False,
    ) -> list[int]:
        out: set[int] = set()
        for tgt in targets:
            if not tgt:
                continue
            buckets = [self.by_first_char.get(tgt[0], ())]
            if allow_leading_ws:
                buckets.append(self.ws_prefixed_by_first_char.get(tgt[0], ()))
            for bucket in buckets:
                for tid, piece in bucket:
                    if tgt.startswith(piece):
                        out.add(tid)
                    elif allow_trailing_nl and piece.startswith(tgt):
                        tail = piece[len(tgt) :]
                        if tail and all(ch in " \t\r\n" for ch in tail):
                            out.add(tid)
        return sorted(out)


class ToolCallGrammarFSM:
    """Scoped FSM: passive during ``<think>`` and prose; constrains declared names inside ``<tool_call>``."""

    def __init__(
        self,
        vocab_index: GrammarVocabIndex,
        tool_schemas: dict[str, dict[str, str]],
        tool_call_token_id: Optional[int],
        close_tool_call_token_id: Optional[int],
        assistant_prefill: str = "",
    ) -> None:
        self.vocab = vocab_index
        self.tool_names: tuple[str, ...] = tuple(sorted(tool_schemas.keys()))
        self.tool_params: dict[str, tuple[str, ...]] = {
            k: tuple(sorted(v.keys())) for k, v in tool_schemas.items()
        }
        self.tool_call_id = tool_call_token_id
        self.close_tool_call_id = close_tool_call_token_id
        self.active: bool = False
        self.buf: str = ""
        self._mask_cache: dict[tuple[Any, ...], Optional[list[int]]] = {}

        if assistant_prefill.startswith("<tool_call>"):
            self.active = True
            self.buf = assistant_prefill[len("<tool_call>") :]

    def on_token(self, token_id: int) -> None:
        if not self.tool_names:
            return
        if not self.active:
            if self.tool_call_id is not None and token_id == self.tool_call_id:
                self.active = True
                self.buf = ""
            else:
                piece = self.vocab.id_to_piece.get(token_id, "")
                if "<tool_call>" in piece:
                    self.active = True
                    self.buf = piece.split("<tool_call>", 1)[1]
            return

        if self.close_tool_call_id is not None and token_id == self.close_tool_call_id:
            self.active = False
            self.buf = ""
            return
        piece = self.vocab.id_to_piece.get(token_id, "")
        self.buf += piece
        if "</tool_call>" in self.buf:
            self.active = False
            self.buf = ""

    def _allowed_for_targets(
        self,
        key: tuple[Any, ...],
        targets: list[str],
        *,
        include_ws: bool = False,
        include_close_tc: bool = False,
        allow_trailing_nl: bool = False,
    ) -> Optional[list[int]]:
        if key in self._mask_cache:
            return self._mask_cache[key]
        ids = set(
            self.vocab.match_prefixes(
                targets,
                allow_leading_ws=include_ws,
                allow_trailing_nl=allow_trailing_nl,
            )
        )
        if include_ws:
            ids.update(self.vocab.ws_ids)
        if include_close_tc and self.close_tool_call_id is not None:
            ids.add(self.close_tool_call_id)
        res = sorted(ids) if ids else None
        self._mask_cache[key] = res
        return res

    def allowed_token_ids(self) -> Optional[list[int]]:
        if not self.active or not self.tool_names:
            return None

        s = self.buf.lstrip(" \t\r\n")
        fn_open_targets = [f"<function={n}>" for n in self.tool_names]

        if not s:
            json_starts = ['{"name": "', '{"arguments":', "{"]
            return self._allowed_for_targets(
                ("tc_open",),
                fn_open_targets + json_starts,
                include_ws=True,
                allow_trailing_nl=True,
            )

        if s.startswith("{"):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, dict) and isinstance(parsed.get("name"), str) and parsed["name"] in self.tool_params:
                    return self._allowed_for_targets(
                        ("json_closed",),
                        ["</tool_call>"],
                        include_ws=True,
                        include_close_tc=True,
                        allow_trailing_nl=True,
                    )
            except json.JSONDecodeError:
                pass
            m_name = re.search(r'"name"\s*:\s*"([^"]*)$', s)
            if m_name:
                partial = m_name.group(1)
                cands: list[str] = []
                for n in self.tool_names:
                    if n.startswith(partial):
                        rem = n[len(partial) :]
                        cands.extend((f'{rem}"', f'{rem}",', f'{rem}"}}', f'{rem}" '))
                if cands:
                    return self._allowed_for_targets(
                        ("json_name", partial), cands, allow_trailing_nl=True
                    )
            return None

        if s.startswith("<") and ">" not in s:
            rem_targets = [t[len(s) :] for t in fn_open_targets if t.startswith(s) and len(t) > len(s)]
            if rem_targets:
                return self._allowed_for_targets(
                    ("xml_open_fn", s), rem_targets, allow_trailing_nl=True
                )
            return None

        if s.startswith("<function=") and ">" in s:
            after_eq = s[len("<function=") :]
            fn_name, rest = after_eq.split(">", 1)
            if fn_name not in self.tool_params:
                return None

            last_p_open = rest.rfind("<parameter=")
            last_p_close = rest.rfind("</parameter>")
            if last_p_open > last_p_close:
                p_after = rest[last_p_open + len("<parameter=") :]
                if ">" not in p_after:
                    declared = self.tool_params.get(fn_name, ())
                    if declared:
                        cands = [f"{p[len(p_after):]}>" for p in declared if p.startswith(p_after)]
                        if cands:
                            return self._allowed_for_targets(
                                ("xml_param", fn_name, p_after), cands, allow_trailing_nl=True
                            )
                    return None
                return None

            tail = rest[last_p_close + len("</parameter>") :] if last_p_close != -1 else rest
            if "</function>" in tail:
                return self._allowed_for_targets(
                    ("xml_close_tc",),
                    ["</tool_call>"],
                    include_ws=True,
                    include_close_tc=True,
                    allow_trailing_nl=True,
                )

            tail_s = tail.lstrip(" \t\r\n")
            declared_params = self.tool_params.get(fn_name, ())
            all_next = ["</function>"] + [f"<parameter={p}>" for p in declared_params]
            if not tail_s:
                return self._allowed_for_targets(
                    ("xml_between", fn_name),
                    all_next,
                    include_ws=True,
                    allow_trailing_nl=True,
                )
            rem_next = [t[len(tail_s) :] for t in all_next if t.startswith(tail_s) and len(t) > len(tail_s)]
            if rem_next:
                return self._allowed_for_targets(
                    ("xml_between_rem", fn_name, tail_s),
                    rem_next,
                    allow_trailing_nl=True,
                )
            return None

        return None

    def apply_mask(self, logits: torch.Tensor) -> torch.Tensor:
        allowed = self.allowed_token_ids()
        if not allowed:
            return logits
        vocab_size = logits.shape[-1]
        valid = [tid for tid in allowed if 0 <= tid < vocab_size]
        if not valid:
            return logits
        masked = torch.full_like(logits, float("-inf"))
        idx = torch.tensor(valid, device=logits.device, dtype=torch.long)
        masked.index_copy_(-1, idx, logits.index_select(-1, idx))
        return masked


class _SpanRule:
    def __init__(self, rule, defaults):
        if not isinstance(rule, dict):
            raise OpenAIAPIError(400, "Each constrained span rule must be an object.")
        self.trigger = rule.get("trigger")
        self.name = rule.get("name", self.trigger)
        self.threshold = rule.get("min_allowed_prob", defaults.get("min_allowed_prob", 0.05))
        self.pool = rule.get("case_insensitive_pool", defaults.get("case_insensitive_pool", True))
        self.terminators = rule.get("terminators", ["\n"])
        values = rule.get("allowed_values")
        if not isinstance(self.trigger, str) or not self.trigger or not isinstance(self.name, str):
            raise OpenAIAPIError(400, "A constrained span requires a non-empty literal trigger and a string name.")
        if type(self.threshold) not in (float, int) or not 0 <= self.threshold <= 1:
            raise OpenAIAPIError(400, "min_allowed_prob must be between 0 and 1.")
        if not isinstance(self.pool, bool):
            raise OpenAIAPIError(400, "case_insensitive_pool must be a boolean.")
        for items in (values, self.terminators):
            if not isinstance(items, list) or not items or not all(isinstance(x, str) and x for x in items):
                raise OpenAIAPIError(400, "allowed_values and terminators must be non-empty lists of non-empty strings.")

        # Character edges allow every tokenization, including pieces crossing into the delimiter.
        self.root = {}
        for value in values:
            node = self.root
            for ch in value:
                node = node.setdefault(ch, {})
            for term in self.terminators:
                end = node
                for ch in term:
                    end = end.setdefault(ch, {})
                end[None] = True


class _ConstrainedSpans:
    def __init__(self, config, thinking=False):
        if not isinstance(config, dict):
            raise OpenAIAPIError(400, "constrained_spans must be an object.")
        rules = config.get("rules", [config])
        self.on_abort = config.get("on_abort", "release")
        if self.on_abort not in ("release", "stop") or not isinstance(rules, list) or not rules:
            raise OpenAIAPIError(400, "Expected non-empty rules and on_abort set to 'release' or 'stop'.")
        self.rules = [_SpanRule(rule, config) for rule in rules]
        self.tail_len = max(len("</think>"), max(len(r.trigger) for r in self.rules))
        self.thinking = thinking
        self.tail = ""
        self.rule = None
        self.prefix = ""
        self.released = False
        self.stopped = False
        self.telemetry = {"spans_entered": 0, "aborts": []}

    @property
    def active(self):
        return self.rule is not None and not self.released

    def advance(self, piece):
        if self.rule is not None:
            self.prefix += piece
            if self.released:
                if not any(t in self.prefix for t in self.rule.terminators):
                    self.prefix = self.prefix[-max(map(len, self.rule.terminators)):]
                    return
            else:
                for ch in piece:
                    self.node = self.node[ch]
                if None not in self.node:
                    return
            self.rule = None
            self.released = False
            self.tail = ""
            return

        tail = self.tail + piece
        opened, closed = tail.rfind("<think>"), tail.rfind("</think>")
        if opened > closed:
            self.thinking = True
        elif closed >= 0:
            self.thinking = False
            tail = tail[closed + len("</think>"):]
        self.tail = tail[-self.tail_len:]
        if self.thinking:
            return
        for rule in self.rules:
            if self.tail.endswith(rule.trigger):
                self.rule = rule
                self.node = rule.root
                self.prefix = ""
                self.telemetry["spans_entered"] += 1
                break

    def mask(self, logits, pieces, case_groups, max_piece):
        rule = self.rule
        groups = {}
        stack = [(self.node, "")]
        while stack:
            node, prefix = stack.pop()
            for ch, child in node.items():
                if ch is None:
                    continue
                piece = prefix + ch
                if len(piece) < max_piece:
                    stack.append((child, piece))
                key = piece.lower()
                for tid in case_groups.get(key, ()):
                    if pieces[tid] == piece and tid < logits.shape[-1]:
                        groups.setdefault(key if rule.pool else tid, []).append(tid)

        variants = [[i for i in case_groups[key] if i < logits.shape[-1]] if rule.pool else [key] for key in groups]
        ids = torch.tensor([i for group in variants for i in group], device=logits.device, dtype=torch.long)
        raw = logits.reshape(-1).float()
        probs = raw.softmax(dim=-1)
        mass = probs.index_select(0, ids).sum().item()
        if not groups or mass < rule.threshold:
            probs.index_fill_(0, ids, -1)
            values, indices = probs.topk(min(5, probs.numel()))
            self.telemetry["aborts"].append({
                "rule": rule.name, "prefix": self.prefix, "p_allowed": mass, "threshold": rule.threshold,
                "top_rejected_tokens": [
                    {"token": pieces.get(i, ""), "prob": v}
                    for i, v in zip(indices.tolist(), values.tolist()) if v > 0
                ],
            })
            self.stopped = self.on_abort == "stop"
            self.released = True
            return logits.clone()

        masked = torch.full_like(raw, -torch.inf)
        if rule.pool:
            # Group by width so all variants of the same size share one GPU reduction.
            by_width = {}
            for canonical, group in zip(groups.values(), variants):
                by_width.setdefault(len(group), []).append((canonical, group))
            for rows in by_width.values():
                canonical, group_ids = zip(*rows)
                scores = torch.logsumexp(raw[torch.tensor(group_ids, device=raw.device)], dim=-1)
                if all(len(c) == 1 for c in canonical):
                    masked[[c[0] for c in canonical]] = scores
                else:
                    for targets, score in zip(canonical, scores.unbind()):
                        masked[targets] = score - math.log(len(targets))
        else:
            masked.index_copy_(0, ids, raw.index_select(0, ids))
        return masked.view_as(logits).to(logits.dtype)


# ---------------------------------------------------------------------------
# In-VRAM HybridPrefixCache (GDN + QSA + PLE + optional MTP, with Pinned Root Pool)
# ---------------------------------------------------------------------------
@dataclass
class HybridPrefixSnapshot:
    keys: tuple[Any, ...]  # int for text tokens, ("img", sha256, idx) for visual slots
    seq_len: int
    layer_states: list[Any]
    ple_state: Optional[tuple[torch.Tensor, list[int]]]
    mtp_state: Optional[tuple[Any, torch.Tensor]]
    created_at: float


class HybridPrefixCache:
    """In-VRAM LRU cache for Qwen4 hybrid (GDN + QSA + PLE + optional MTP) exact prefix snapshots.

    Maintains a pinned root pool (``max_root_slots``) for standalone ``[system + # Tools]``
    prefixes so multi-turn session traffic never evicts the shared Turn-1 root snapshot.
    """

    def __init__(
        self,
        max_slots: int = 8,
        max_root_slots: int = DEFAULT_ROOT_PREFIX_SLOTS,
        *,
        disk_dir: Optional[str | Path] = None,
        disk_max_mb: int = 2048,
        model_fingerprint: str = "",
    ) -> None:
        self.max_slots = max(0, int(max_slots))
        self.max_root_slots = max(1, int(max_root_slots)) if self.max_slots > 0 else 0
        self._entries: OrderedDict[tuple[Any, ...], HybridPrefixSnapshot] = OrderedDict()
        self._root_entries: OrderedDict[tuple[Any, ...], HybridPrefixSnapshot] = OrderedDict()
        self.hits = 0
        self.root_hits = 0
        self.misses = 0
        self.disk_hits = 0
        self.disk_writes = 0
        self.disk_evictions = 0
        self.disk_dir: Optional[Path] = Path(disk_dir).expanduser() if disk_dir else None
        self.disk_max_bytes = max(0, int(disk_max_mb)) * 1024 * 1024 if self.disk_dir is not None else 0
        self.model_fingerprint = str(model_fingerprint or "")
        self._disk_index: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._disk_all_entries: dict[str, dict[str, Any]] = {}
        self._disk_total_bytes = 0
        self._spill_lock = threading.RLock()
        self._spill_cond = threading.Condition(self._spill_lock)
        self._spill_non_root_queue: deque[tuple[str, HybridPrefixSnapshot, str]] = deque()
        self._spill_root_slot: Optional[tuple[str, HybridPrefixSnapshot, str]] = None
        self._pending_by_hash: dict[str, tuple[HybridPrefixSnapshot, bool, str]] = {}
        self._spill_inflight = 0
        self._spill_thread: Optional[threading.Thread] = None
        if self.disk_dir is not None and self.disk_max_bytes > 0:
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            self._load_disk_index()

    def set_model_fingerprint(self, fingerprint: str) -> None:
        fp = str(fingerprint or "")
        with self._spill_lock:
            if fp == self.model_fingerprint:
                return
            if self._spill_root_slot is not None and self._spill_root_slot[2] != fp:
                old_khash, old_snap, _ = self._spill_root_slot
                cur = self._pending_by_hash.get(old_khash)
                if cur is not None and cur[0] is old_snap:
                    self._pending_by_hash.pop(old_khash, None)
                self._spill_root_slot = None
            kept_non_root: deque[tuple[str, HybridPrefixSnapshot, str]] = deque()
            for item_khash, item_snap, item_fp in self._spill_non_root_queue:
                if item_fp == fp:
                    kept_non_root.append((item_khash, item_snap, item_fp))
                else:
                    cur = self._pending_by_hash.get(item_khash)
                    if cur is not None and cur[0] is item_snap:
                        self._pending_by_hash.pop(item_khash, None)
            self._spill_non_root_queue = kept_non_root
            self.model_fingerprint = fp
            if self.disk_dir is not None and self.disk_max_bytes > 0:
                self._load_disk_index()

    @staticmethod
    def _encode_keys(keys: tuple[Any, ...]) -> list[Any]:
        return [[k[0], k[1], int(k[2])] if isinstance(k, tuple) else int(k) for k in keys]

    @staticmethod
    def _decode_keys(raw: list[Any]) -> tuple[Any, ...]:
        return tuple((str(k[0]), str(k[1]), int(k[2])) if isinstance(k, list) else int(k) for k in raw)

    def _disk_key_hash(self, encoded_keys: list[Any], model_fingerprint: str) -> str:
        raw = (model_fingerprint + "\0" + json.dumps(encoded_keys, separators=(",", ":"))).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:32]

    def _load_disk_index(self) -> None:
        self._disk_index.clear()
        self._disk_all_entries.clear()
        self._disk_total_bytes = 0
        if self.disk_dir is None or not self.disk_dir.is_dir():
            return
        for meta_path in sorted(self.disk_dir.glob("*.json")):
            if meta_path.name.startswith(".") or ".tmp" in meta_path.name:
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if not isinstance(meta, dict):
                    continue
                khash = str(meta.get("key_hash") or meta_path.stem)
                st_path = self.disk_dir / f"{khash}.safetensors"
                if not st_path.is_file():
                    continue
                sz = int(meta.get("size_bytes") or (st_path.stat().st_size + meta_path.stat().st_size))
                keys = self._decode_keys(meta["keys"])
                rec = {
                    **meta,
                    "key_hash": khash,
                    "keys_tuple": keys,
                    "size_bytes": sz,
                    "last_used": float(meta.get("last_used") or meta.get("created_at") or 0.0),
                    "st_path": st_path,
                    "meta_path": meta_path,
                }
                self._disk_all_entries[khash] = rec
                self._disk_total_bytes += sz
                if str(meta.get("model_fingerprint") or "") == self.model_fingerprint:
                    self._disk_index[keys] = rec
            except Exception:
                continue

    def _remove_disk_entry(self, khash: str) -> None:
        rec = self._disk_all_entries.pop(khash, None)
        if rec is None:
            return
        self._disk_total_bytes = max(0, self._disk_total_bytes - int(rec.get("size_bytes") or 0))
        keys = rec.get("keys_tuple")
        if keys in self._disk_index and self._disk_index[keys].get("key_hash") == khash:
            self._disk_index.pop(keys, None)
        for p_key in ("st_path", "meta_path"):
            p = rec.get(p_key)
            if isinstance(p, Path):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass

    def _prune_disk_roots_except(
        self,
        keep_khash: Optional[str] = None,
        *,
        model_fingerprint: Optional[str] = None,
    ) -> int:
        fp = self.model_fingerprint if model_fingerprint is None else str(model_fingerprint)
        stale = [
            khash
            for khash, rec in list(self._disk_all_entries.items())
            if rec.get("is_root")
            and str(rec.get("model_fingerprint") or "") == fp
            and khash != keep_khash
        ]
        for khash in stale:
            self._remove_disk_entry(khash)
        return len(stale)

    def _effective_disk_budget_bytes(self) -> int:
        if self.disk_dir is None or self.disk_max_bytes <= 0:
            return 0
        try:
            free_bytes = int(shutil.disk_usage(self.disk_dir).free)
        except OSError:
            return self.disk_max_bytes
        avail = max(0, free_bytes) + max(0, int(self._disk_total_bytes))
        return min(self.disk_max_bytes, int(0.25 * avail))

    def _evict_disk_if_needed(self, incoming_bytes: int = 0) -> None:
        budget = self._effective_disk_budget_bytes()
        if budget <= 0:
            return
        # Strictly evict only non-root entries; reserved is_root=True slots are never evicted by budget pressure.
        while self._disk_total_bytes + incoming_bytes > budget:
            non_roots = [r for r in self._disk_all_entries.values() if not r.get("is_root")]
            if not non_roots:
                break
            victim = min(non_roots, key=lambda r: float(r.get("last_used") or 0.0))
            self._remove_disk_entry(str(victim["key_hash"]))
            self.disk_evictions += 1

    @staticmethod
    def _cpu_contig(t: torch.Tensor) -> torch.Tensor:
        t_cpu = t.detach() if t.device.type == "cpu" else t.detach().to(device="cpu", copy=True)
        return t_cpu.contiguous()

    def _persist_snapshot_to_disk(
        self,
        snap: HybridPrefixSnapshot,
        *,
        is_root: bool,
        model_fingerprint: Optional[str] = None,
    ) -> bool:
        if self.disk_dir is None or self.disk_max_bytes <= 0:
            return False
        encoded_keys = self._encode_keys(snap.keys)
        with self._spill_lock:
            fp = self.model_fingerprint if model_fingerprint is None else str(model_fingerprint)
            khash = self._disk_key_hash(encoded_keys, fp)
            existing = self._disk_all_entries.get(khash)
            if existing is not None and isinstance(existing.get("st_path"), Path) and existing["st_path"].is_file():
                existing["last_used"] = time.time()
                return False
        try:
            from safetensors.torch import save_file as safetensors_save_file
        except Exception:
            return False

        with self._spill_lock:
            if is_root:
                self._prune_disk_roots_except(keep_khash=khash, model_fingerprint=fp)
        st_path = self.disk_dir / f"{khash}.safetensors"
        meta_path = self.disk_dir / f"{khash}.json"
        if st_path.is_file() and meta_path.is_file():
            return False

        tensors: dict[str, torch.Tensor] = {}
        layer_meta: list[dict[str, Any]] = []
        for idx, st in enumerate(snap.layer_states):
            kind = st[0]
            if kind == "gdn":
                _, conv_s, rec_s = st
                tensors[f"l.{idx}.gdn.conv"] = self._cpu_contig(conv_s)
                tensors[f"l.{idx}.gdn.rec"] = self._cpu_contig(rec_s)
                layer_meta.append({"kind": "gdn"})
            elif kind == "qsa":
                _, k_s, v_s, k_raw_s, pos_raw_s, k_pool_s, n_pools = st
                tensors[f"l.{idx}.qsa.k"] = self._cpu_contig(k_s)
                tensors[f"l.{idx}.qsa.v"] = self._cpu_contig(v_s)
                if k_raw_s is not None:
                    tensors[f"l.{idx}.qsa.k_raw"] = self._cpu_contig(k_raw_s)
                if pos_raw_s is not None:
                    tensors[f"l.{idx}.qsa.pos_raw"] = self._cpu_contig(pos_raw_s)
                if k_pool_s is not None:
                    tensors[f"l.{idx}.qsa.k_pool"] = self._cpu_contig(k_pool_s)
                layer_meta.append({"kind": "qsa", "n_pools": int(n_pools)})
            elif kind == "fixed_kv":
                _, k_s, v_s = st
                tensors[f"l.{idx}.fixed.k"] = self._cpu_contig(k_s)
                tensors[f"l.{idx}.fixed.v"] = self._cpu_contig(v_s)
                layer_meta.append({"kind": "fixed_kv"})
            else:
                return False

        ple_token_history: Optional[list[int]] = None
        if snap.ple_state is not None:
            tensors["ple.conv"] = self._cpu_contig(snap.ple_state[0])
            ple_token_history = [int(x) for x in snap.ple_state[1]]

        mtp_n_pools: Optional[int] = None
        if snap.mtp_state is not None:
            mtp_qsa_st, saved_hc = snap.mtp_state
            _, mk_s, mv_s, mk_raw_s, mpos_raw_s, mk_pool_s, mn_pools = mtp_qsa_st
            tensors["mtp.k"] = self._cpu_contig(mk_s)
            tensors["mtp.v"] = self._cpu_contig(mv_s)
            if mk_raw_s is not None:
                tensors["mtp.k_raw"] = self._cpu_contig(mk_raw_s)
            if mpos_raw_s is not None:
                tensors["mtp.pos_raw"] = self._cpu_contig(mpos_raw_s)
            if mk_pool_s is not None:
                tensors["mtp.k_pool"] = self._cpu_contig(mk_pool_s)
            tensors["mtp.res_hc"] = self._cpu_contig(saved_hc)
            mtp_n_pools = int(mn_pools)

        est_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
        with self._spill_lock:
            self._evict_disk_if_needed(est_bytes)
            budget = self._effective_disk_budget_bytes()
            if not is_root and (budget <= 0 or self._disk_total_bytes + est_bytes > budget):
                return False

        pid_tid = f"{os.getpid()}.{threading.get_ident()}"
        st_tmp = self.disk_dir / f".{khash}.safetensors.{pid_tid}.tmp"
        meta_tmp = self.disk_dir / f".{khash}.json.{pid_tid}.tmp"
        try:
            safetensors_save_file(tensors, str(st_tmp))
            st_sz = st_tmp.stat().st_size
            now = time.time()
            meta = {
                "schema_version": 1,
                "key_hash": khash,
                "model_fingerprint": fp,
                "is_root": bool(is_root),
                "seq_len": int(snap.seq_len),
                "keys": encoded_keys,
                "layer_meta": layer_meta,
                "ple_token_history": ple_token_history,
                "mtp_n_pools": mtp_n_pools,
                "size_bytes": st_sz,
                "created_at": float(snap.created_at),
                "last_used": now,
            }
            meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            actual_bytes = st_sz + len(meta_bytes)
            meta["size_bytes"] = actual_bytes
            meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            actual_bytes = st_sz + len(meta_bytes)
            meta_tmp.write_bytes(meta_bytes)
            with self._spill_lock:
                existing = self._disk_all_entries.get(khash)
                if existing is not None and isinstance(existing.get("st_path"), Path) and existing["st_path"].is_file():
                    existing["last_used"] = time.time()
                    for p in (st_tmp, meta_tmp):
                        try:
                            p.unlink(missing_ok=True)
                        except Exception:
                            pass
                    return False
                self._evict_disk_if_needed(actual_bytes)
                budget = self._effective_disk_budget_bytes()
                if not is_root and (budget <= 0 or self._disk_total_bytes + actual_bytes > budget):
                    for p in (st_tmp, meta_tmp):
                        try:
                            p.unlink(missing_ok=True)
                        except Exception:
                            pass
                    return False
                os.replace(st_tmp, st_path)
                os.replace(meta_tmp, meta_path)
                rec = {
                    **meta,
                    "keys_tuple": snap.keys,
                    "st_path": st_path,
                    "meta_path": meta_path,
                }
                self._disk_all_entries[khash] = rec
                if fp == self.model_fingerprint:
                    self._disk_index[snap.keys] = rec
                self._disk_total_bytes += actual_bytes
                self.disk_writes += 1
            return True
        except Exception:
            for p in (st_tmp, meta_tmp):
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            return False

    def _load_snapshot_from_disk(self, rec: dict[str, Any]) -> Optional[HybridPrefixSnapshot]:
        try:
            from safetensors.torch import load_file as safetensors_load_file

            tensors = safetensors_load_file(str(rec["st_path"]), device="cpu")
        except Exception:
            self._remove_disk_entry(str(rec["key_hash"]))
            return None

        layer_states: list[Any] = []
        for idx, lm in enumerate(rec.get("layer_meta") or ()):
            kind = lm.get("kind")
            if kind == "gdn":
                layer_states.append(("gdn", tensors[f"l.{idx}.gdn.conv"], tensors[f"l.{idx}.gdn.rec"]))
            elif kind == "qsa":
                layer_states.append((
                    "qsa",
                    tensors[f"l.{idx}.qsa.k"],
                    tensors[f"l.{idx}.qsa.v"],
                    tensors.get(f"l.{idx}.qsa.k_raw"),
                    tensors.get(f"l.{idx}.qsa.pos_raw"),
                    tensors.get(f"l.{idx}.qsa.k_pool"),
                    int(lm.get("n_pools") or 0),
                ))
            elif kind == "fixed_kv":
                layer_states.append(("fixed_kv", tensors[f"l.{idx}.fixed.k"], tensors[f"l.{idx}.fixed.v"]))
            else:
                return None

        ple_state: Optional[tuple[torch.Tensor, list[int]]] = None
        if rec.get("ple_token_history") is not None and "ple.conv" in tensors:
            ple_state = (tensors["ple.conv"], [int(x) for x in rec["ple_token_history"]])

        mtp_state: Optional[tuple[Any, torch.Tensor]] = None
        if rec.get("mtp_n_pools") is not None and "mtp.res_hc" in tensors:
            mtp_qsa = (
                "qsa",
                tensors["mtp.k"],
                tensors["mtp.v"],
                tensors.get("mtp.k_raw"),
                tensors.get("mtp.pos_raw"),
                tensors.get("mtp.k_pool"),
                int(rec["mtp_n_pools"]),
            )
            mtp_state = (mtp_qsa, tensors["mtp.res_hc"])

        rec["last_used"] = time.time()
        return HybridPrefixSnapshot(
            keys=rec["keys_tuple"],
            seq_len=int(rec["seq_len"]),
            layer_states=layer_states,
            ple_state=ple_state,
            mtp_state=mtp_state,
            created_at=float(rec.get("created_at") or time.time()),
        )

    def _enqueue_disk_spill(self, snap: HybridPrefixSnapshot, *, is_root: bool) -> None:
        if self.disk_dir is None or self.disk_max_bytes <= 0:
            return
        encoded_keys = self._encode_keys(snap.keys)
        with self._spill_lock:
            fp = self.model_fingerprint
            khash = self._disk_key_hash(encoded_keys, fp)
            existing = self._disk_all_entries.get(khash)
            if existing is not None:
                existing["last_used"] = time.time()
                return
            if khash in self._pending_by_hash:
                return
        # Offload GPU-resident tensors to CPU RAM before queueing so pending/in-flight spills
        # never pin VRAM across memory-reclamation callbacks or slow disk writes.
        cpu_snap, _ = self._offload_snapshot_to_cpu(snap)
        with self._spill_lock:
            if fp != self.model_fingerprint:
                return
            existing = self._disk_all_entries.get(khash)
            if existing is not None:
                existing["last_used"] = time.time()
                return
            if khash in self._pending_by_hash:
                return
            if is_root:
                if self._spill_root_slot is not None:
                    old_khash, _, _ = self._spill_root_slot
                    if old_khash != khash:
                        self._pending_by_hash.pop(old_khash, None)
                self._spill_root_slot = (khash, cpu_snap, fp)
                self._pending_by_hash[khash] = (cpu_snap, True, fp)
            else:
                if len(self._spill_non_root_queue) >= 2:
                    old_khash, _, _ = self._spill_non_root_queue.popleft()
                    self._pending_by_hash.pop(old_khash, None)
                self._spill_non_root_queue.append((khash, cpu_snap, fp))
                self._pending_by_hash[khash] = (cpu_snap, False, fp)
            if self._spill_thread is None or not self._spill_thread.is_alive():
                self._spill_thread = threading.Thread(
                    target=self._spill_worker_loop,
                    name="openai-kv-disk-spill",
                    daemon=True,
                )
                self._spill_thread.start()
            self._spill_cond.notify_all()

    def _pop_next_spill(self) -> tuple[str, HybridPrefixSnapshot, bool, str]:
        with self._spill_lock:
            while self._spill_root_slot is None and not self._spill_non_root_queue:
                self._spill_cond.wait()
            if self._spill_root_slot is not None:
                khash, snap, fp = self._spill_root_slot
                self._spill_root_slot = None
                is_root = True
            else:
                khash, snap, fp = self._spill_non_root_queue.popleft()
                is_root = False
            self._spill_inflight += 1
            return khash, snap, is_root, fp

    def _run_one_spill(
        self,
        khash: str,
        snap: HybridPrefixSnapshot,
        *,
        is_root: bool,
        model_fingerprint: str,
    ) -> None:
        try:
            self._persist_snapshot_to_disk(snap, is_root=is_root, model_fingerprint=model_fingerprint)
        except Exception:
            pass
        finally:
            with self._spill_lock:
                cur = self._pending_by_hash.get(khash)
                if cur is not None and cur[0] is snap:
                    self._pending_by_hash.pop(khash, None)
                self._spill_inflight -= 1
                self._spill_cond.notify_all()

    def _spill_worker_loop(self) -> None:
        while True:
            item = self._pop_next_spill()
            try:
                self._run_one_spill(item[0], item[1], is_root=item[2], model_fingerprint=item[3])
            finally:
                item = None

    def flush_to_disk(self, timeout_s: float = 5.0) -> int:
        """Wait for pending async spills and persist any active RAM snapshots not yet on disk."""
        if self.disk_dir is None or self.disk_max_bytes <= 0:
            return 0
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        with self._spill_lock:
            while (
                self._spill_root_slot is not None
                or self._spill_non_root_queue
                or self._spill_inflight > 0
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._spill_cond.wait(timeout=remaining)
            fp = self.model_fingerprint
        flushed = 0
        for is_root, pool in ((True, self._root_entries), (False, self._entries)):
            for snap in list(pool.values()):
                if self._persist_snapshot_to_disk(snap, is_root=is_root, model_fingerprint=fp):
                    flushed += 1
        return flushed

    def clear(self) -> int:
        count = len(self._entries) + len(self._root_entries)
        self._entries.clear()
        self._root_entries.clear()
        with self._spill_lock:
            if self._spill_root_slot is not None:
                old_khash, old_snap, _ = self._spill_root_slot
                cur = self._pending_by_hash.get(old_khash)
                if cur is not None and cur[0] is old_snap:
                    self._pending_by_hash.pop(old_khash, None)
                self._spill_root_slot = None
                count += 1
            while self._spill_non_root_queue:
                old_khash, old_snap, _ = self._spill_non_root_queue.popleft()
                cur = self._pending_by_hash.get(old_khash)
                if cur is not None and cur[0] is old_snap:
                    self._pending_by_hash.pop(old_khash, None)
                count += 1
        return count

    @classmethod
    def _offload_snapshot_to_cpu(cls, snap: HybridPrefixSnapshot) -> tuple[HybridPrefixSnapshot, bool]:
        ls, ch1 = cls._offload_obj_to_cpu(snap.layer_states)
        ps, ch2 = cls._offload_obj_to_cpu(snap.ple_state)
        ms, ch3 = cls._offload_obj_to_cpu(snap.mtp_state)
        if ch1 or ch2 or ch3:
            return (
                HybridPrefixSnapshot(
                    keys=snap.keys,
                    seq_len=snap.seq_len,
                    layer_states=ls,
                    ple_state=ps,
                    mtp_state=ms,
                    created_at=snap.created_at,
                ),
                True,
            )
        return snap, False

    @staticmethod
    def _offload_obj_to_cpu(obj: Any) -> tuple[Any, bool]:
        if isinstance(obj, torch.Tensor):
            if obj.is_meta:
                return obj, False
            if obj.device.type != "cpu":
                return obj.detach().to(device="cpu", copy=True), True
            return obj, False
        if isinstance(obj, tuple):
            changed = False
            out = []
            for item in obj:
                new_item, item_changed = HybridPrefixCache._offload_obj_to_cpu(item)
                out.append(new_item)
                changed = changed or item_changed
            return (tuple(out), True) if changed else (obj, False)
        if isinstance(obj, list):
            changed = False
            out_l = []
            for item in obj:
                new_item, item_changed = HybridPrefixCache._offload_obj_to_cpu(item)
                out_l.append(new_item)
                changed = changed or item_changed
            return (out_l, True) if changed else (obj, False)
        return obj, False

    def offload_to_cpu(self) -> int:
        """Move any non-CPU prefix snapshot tensors to CPU RAM while preserving CPU-resident entries."""
        offloaded = 0
        for pool in (self._entries, self._root_entries):
            for key, snap in list(pool.items()):
                cpu_snap, changed = self._offload_snapshot_to_cpu(snap)
                if changed:
                    pool[key] = cpu_snap
                    offloaded += 1
        with self._spill_lock:
            replaced_hashes: set[str] = set()
            if self._spill_root_slot is not None:
                khash, snap, fp = self._spill_root_slot
                cpu_snap, changed = self._offload_snapshot_to_cpu(snap)
                if changed:
                    self._spill_root_slot = (khash, cpu_snap, fp)
                    cur = self._pending_by_hash.get(khash)
                    if cur is not None and cur[0] is snap:
                        self._pending_by_hash[khash] = (cpu_snap, cur[1], cur[2])
                    replaced_hashes.add(khash)
                    offloaded += 1
            if self._spill_non_root_queue:
                updated_queue: deque[tuple[str, HybridPrefixSnapshot, str]] = deque()
                for khash, snap, fp in self._spill_non_root_queue:
                    cpu_snap, changed = self._offload_snapshot_to_cpu(snap)
                    if changed:
                        cur = self._pending_by_hash.get(khash)
                        if cur is not None and cur[0] is snap:
                            self._pending_by_hash[khash] = (cpu_snap, cur[1], cur[2])
                        replaced_hashes.add(khash)
                        offloaded += 1
                    updated_queue.append((khash, cpu_snap, fp))
                self._spill_non_root_queue = updated_queue
            for khash, (snap, is_root, fp) in list(self._pending_by_hash.items()):
                if khash in replaced_hashes:
                    continue
                cpu_snap, changed = self._offload_snapshot_to_cpu(snap)
                if changed:
                    self._pending_by_hash[khash] = (cpu_snap, is_root, fp)
                    offloaded += 1
        return offloaded

    def lookup(self, req_keys: tuple[Any, ...]) -> Optional[HybridPrefixSnapshot]:
        """Find longest exact prefix snapshot strictly shorter than ``len(req_keys)``."""
        if self.max_slots <= 0:
            self.misses += 1
            return None
        req_len = len(req_keys)
        if req_len <= 1:
            self.misses += 1
            return None
        best: Optional[HybridPrefixSnapshot] = None
        best_len = 0
        best_is_root = False
        for is_root, pool in ((False, self._entries), (True, self._root_entries)):
            for snap in pool.values():
                slen = snap.seq_len
                if slen < req_len and slen > best_len:
                    if req_keys[:slen] == snap.keys:
                        best = snap
                        best_len = slen
                        best_is_root = is_root

        # Compare pending async spills and disk index under one lock so we strictly keep
        # the longest prefix match (preferring pending RAM over disk on equal length).
        best_pending: Optional[tuple[HybridPrefixSnapshot, bool]] = None
        best_pending_len = best_len
        best_disk_rec: Optional[dict[str, Any]] = None
        with self._spill_lock:
            for p_snap, p_is_root, p_fp in self._pending_by_hash.values():
                if p_fp != self.model_fingerprint:
                    continue
                slen = p_snap.seq_len
                if slen < req_len and slen > best_pending_len:
                    if req_keys[:slen] == p_snap.keys:
                        best_pending = (p_snap, p_is_root)
                        best_pending_len = slen
            if self._disk_index:
                best_disk_len = best_pending_len
                for d_keys, rec in self._disk_index.items():
                    slen = int(rec.get("seq_len") or 0)
                    if slen < req_len and slen > best_disk_len:
                        if req_keys[:slen] == d_keys:
                            best_disk_rec = rec
                            best_disk_len = slen

        if best_disk_rec is not None:
            restored = self._load_snapshot_from_disk(best_disk_rec)
            if restored is not None:
                d_is_root = bool(best_disk_rec.get("is_root"))
                target_pool = self._root_entries if d_is_root else self._entries
                target_cap = self.max_root_slots if d_is_root else self.max_slots
                if d_is_root:
                    for old_k in [k for k in list(target_pool.keys()) if k != restored.keys]:
                        target_pool.pop(old_k, None)
                target_pool[restored.keys] = restored
                target_pool.move_to_end(restored.keys)
                while len(target_pool) > target_cap:
                    _, ev_snap = target_pool.popitem(last=False)
                    if not d_is_root:
                        self._enqueue_disk_spill(ev_snap, is_root=False)
                self.hits += 1
                self.disk_hits += 1
                if d_is_root:
                    self.root_hits += 1
                return restored

        if best_pending is not None:
            p_snap, p_is_root = best_pending
            target_pool = self._root_entries if p_is_root else self._entries
            target_cap = self.max_root_slots if p_is_root else self.max_slots
            if p_is_root:
                for old_k in [k for k in list(target_pool.keys()) if k != p_snap.keys]:
                    target_pool.pop(old_k, None)
            target_pool[p_snap.keys] = p_snap
            target_pool.move_to_end(p_snap.keys)
            while len(target_pool) > target_cap:
                _, ev_snap = target_pool.popitem(last=False)
                if not p_is_root:
                    self._enqueue_disk_spill(ev_snap, is_root=False)
            self.hits += 1
            if p_is_root:
                self.root_hits += 1
            return p_snap

        if best is not None:
            pool = self._root_entries if best_is_root else self._entries
            pool.move_to_end(best.keys)
            self.hits += 1
            if best_is_root:
                self.root_hits += 1
            return best
        self.misses += 1
        return None

    @staticmethod
    def _snap_tensor(t: torch.Tensor, *, offload_cpu: bool) -> torch.Tensor:
        if t.is_meta:
            return t
        if offload_cpu and t.device.type != "cpu":
            return t.detach().to(device="cpu", copy=True)
        return t.detach().clone()

    @classmethod
    def _clone_qsa_state(
        cls,
        kv: QSAKVCache,
        slen: int,
        slot_idx: Optional[int] = None,
        *,
        offload_cpu: bool = False,
    ) -> tuple[Any, ...]:
        if slot_idx is None:
            k_slice = cls._snap_tensor(kv.key[:, :, :slen], offload_cpu=offload_cpu)
            v_slice = cls._snap_tensor(kv.value[:, :, :slen], offload_cpu=offload_cpu)
            k_raw_s = cls._snap_tensor(kv.k_raw[:, :slen], offload_cpu=offload_cpu) if kv.k_raw is not None else None
            pos_raw_s = (
                cls._snap_tensor(kv.pos_raw[..., :slen], offload_cpu=offload_cpu) if kv.pos_raw is not None else None
            )
            n_pools = slen // kv.compress_ratio if (kv.k_pool is not None and kv.compress_ratio > 1) else 0
            k_pool_s = (
                cls._snap_tensor(kv.k_pool[:, :n_pools], offload_cpu=offload_cpu)
                if (kv.k_pool is not None and n_pools > 0)
                else None
            )
        else:
            b = int(slot_idx)
            k_slice = cls._snap_tensor(kv.key[b : b + 1, :, :slen], offload_cpu=offload_cpu)
            v_slice = cls._snap_tensor(kv.value[b : b + 1, :, :slen], offload_cpu=offload_cpu)
            k_raw_s = (
                cls._snap_tensor(kv.k_raw[b : b + 1, :slen], offload_cpu=offload_cpu) if kv.k_raw is not None else None
            )
            pos_raw_s = (
                cls._snap_tensor(kv.pos_raw[b, :, :slen], offload_cpu=offload_cpu)
                if (kv.pos_raw is not None and kv.pos_raw.ndim == 3)
                else (cls._snap_tensor(kv.pos_raw[:, :slen], offload_cpu=offload_cpu) if kv.pos_raw is not None else None)
            )
            n_pools = slen // kv.compress_ratio if (kv.k_pool is not None and kv.compress_ratio > 1) else 0
            k_pool_s = (
                cls._snap_tensor(kv.k_pool[b : b + 1, :n_pools], offload_cpu=offload_cpu)
                if (kv.k_pool is not None and n_pools > 0)
                else None
            )
        return ("qsa", k_slice, v_slice, k_raw_s, pos_raw_s, k_pool_s, n_pools)

    @staticmethod
    def _restore_qsa_state(kv: QSAKVCache, st: tuple[Any, ...], slen: int) -> None:
        _, k_s, v_s, k_raw_s, pos_raw_s, k_pool_s, n_pools = st
        if slen > 0:
            kv.key[:, :, :slen].copy_(k_s)
            kv.value[:, :, :slen].copy_(v_s)
            if k_raw_s is not None and kv.k_raw is not None:
                kv.k_raw[:, :slen].copy_(k_raw_s)
            if pos_raw_s is not None and kv.pos_raw is not None:
                kv.pos_raw[:, :slen].copy_(pos_raw_s)
            if k_pool_s is not None and kv.k_pool is not None and n_pools > 0:
                kv.k_pool[:, :n_pools].copy_(k_pool_s)
        if isinstance(kv.tracker, dict):
            kv.tracker["step"] = -1
        kv.index = slen

    def save(
        self,
        keys: tuple[Any, ...],
        kv_model: Any,
        *,
        is_root: bool = False,
        mtp_kv: Optional[QSAKVCache] = None,
        last_res_hc: Optional[torch.Tensor] = None,
        slot_idx: Optional[int] = None,
    ) -> None:
        if self.max_slots <= 0:
            return
        seq_len = len(keys)
        if seq_len < 8:
            return
        pool = self._root_entries if is_root else self._entries
        cap = self.max_root_slots if is_root else self.max_slots
        if cap <= 0:
            return
        if keys in pool:
            pool.move_to_end(keys)
            return

        # Under DynamicVRAM (e.g. 12 GB with CLOCK slabs), keep prefix snapshots in CPU RAM
        # so multi-turn 10K+ KV snapshots never steal VRAM from CLOCK slabs or evict lm_head / tail CUDA graphs.
        offload_cpu = bool(getattr(comfy.memory_management, "aimdo_enabled", False))
        layer_states: list[Any] = []
        for kv in kv_model.caches:
            if isinstance(kv, Qwen4LinearKV):
                if slot_idx is None:
                    cs = self._snap_tensor(kv.conv_state, offload_cpu=offload_cpu)
                    rs = self._snap_tensor(kv.recurrent_state, offload_cpu=offload_cpu)
                else:
                    b = int(slot_idx)
                    cs = self._snap_tensor(kv.conv_state[b : b + 1], offload_cpu=offload_cpu)
                    rs = self._snap_tensor(kv.recurrent_state[b : b + 1], offload_cpu=offload_cpu)
                layer_states.append(("gdn", cs, rs))
            elif isinstance(kv, QSAKVCache):
                layer_states.append(self._clone_qsa_state(kv, seq_len, slot_idx=slot_idx, offload_cpu=offload_cpu))
            elif isinstance(kv, FixedKVCache):
                if slot_idx is None:
                    ks = self._snap_tensor(kv.key[:, :, :seq_len], offload_cpu=offload_cpu)
                    vs = self._snap_tensor(kv.value[:, :, :seq_len], offload_cpu=offload_cpu)
                else:
                    b = int(slot_idx)
                    ks = self._snap_tensor(kv.key[b : b + 1, :, :seq_len], offload_cpu=offload_cpu)
                    vs = self._snap_tensor(kv.value[b : b + 1, :, :seq_len], offload_cpu=offload_cpu)
                layer_states.append(("fixed_kv", ks, vs))
            else:
                return

        ple_snap: Optional[tuple[torch.Tensor, list[int]]] = None
        if getattr(kv_model, "extra_caches", None):
            ple = kv_model.extra_caches[0]
            if isinstance(ple, PLEState):
                if slot_idx is None:
                    ple_snap = (self._snap_tensor(ple.conv_state, offload_cpu=offload_cpu), list(ple.token_history))
                else:
                    b = int(slot_idx)
                    hist_b = ple.token_histories[b] if b < len(ple.token_histories) else []
                    ple_snap = (self._snap_tensor(ple.conv_state[b : b + 1], offload_cpu=offload_cpu), list(hist_b))

        mtp_snap: Optional[tuple[Any, torch.Tensor]] = None
        if slot_idx is None and mtp_kv is not None and last_res_hc is not None and seq_len >= 1:
            mtp_snap = (
                self._clone_qsa_state(mtp_kv, max(0, seq_len - 1), offload_cpu=offload_cpu),
                self._snap_tensor(last_res_hc, offload_cpu=offload_cpu),
            )

        snap = HybridPrefixSnapshot(
            keys=keys,
            seq_len=seq_len,
            layer_states=layer_states,
            ple_state=ple_snap,
            mtp_state=mtp_snap,
            created_at=time.time(),
        )
        pool[keys] = snap
        if is_root:
            for old_k in [k for k in list(pool.keys()) if k != keys]:
                pool.pop(old_k, None)
            self._enqueue_disk_spill(snap, is_root=True)
        while len(pool) > cap:
            _, ev_snap = pool.popitem(last=False)
            if not is_root:
                self._enqueue_disk_spill(ev_snap, is_root=False)

    def restore_into(
        self,
        snap: HybridPrefixSnapshot,
        kv_model: Any,
        *,
        mtp_kv: Optional[QSAKVCache] = None,
    ) -> tuple[int, Optional[torch.Tensor]]:
        """Restore snapshot directly into the resident pooled ``KVCacheModel``."""
        slen = snap.seq_len
        for kv, st in zip(kv_model.caches, snap.layer_states):
            kind = st[0]
            if kind == "gdn":
                _, conv_s, rec_s = st
                kv.conv_state.copy_(conv_s)
                kv.recurrent_state.copy_(rec_s)
                kv.index = slen
            elif kind == "qsa":
                self._restore_qsa_state(kv, st, slen)
            elif kind == "fixed_kv":
                _, k_s, v_s = st
                kv.key[:, :, :slen].copy_(k_s)
                kv.value[:, :, :slen].copy_(v_s)
                kv.index = slen

        if getattr(kv_model, "extra_caches", None) and snap.ple_state is not None:
            ple = kv_model.extra_caches[0]
            if isinstance(ple, PLEState):
                ple.conv_state.copy_(snap.ple_state[0])
                ple.token_history.clear()
                ple.token_history.extend(snap.ple_state[1])
                ple.index = slen

        restored_last_hc: Optional[torch.Tensor] = None
        if mtp_kv is not None and snap.mtp_state is not None:
            mtp_qsa_st, saved_hc = snap.mtp_state
            self._restore_qsa_state(mtp_kv, mtp_qsa_st, max(0, slen - 1))
            dst_dev = mtp_kv.key.device if mtp_kv.key is not None else saved_hc.device
            restored_last_hc = saved_hc.to(device=dst_dev, copy=True)
        return slen, restored_last_hc

    def stats(self) -> dict[str, Any]:
        entries = list(self._entries.values())
        root_entries = list(self._root_entries.values())
        return {
            "slots_used": len(entries),
            "max_slots": self.max_slots,
            "root_slots_used": len(root_entries),
            "max_root_slots": self.max_root_slots,
            "hits": self.hits,
            "root_hits": self.root_hits,
            "misses": self.misses,
            "disk_slots_used": len(self._disk_index),
            "disk_hits": self.disk_hits,
            "disk_writes": self.disk_writes,
            "disk_evictions": self.disk_evictions,
            "disk_bytes": self._disk_total_bytes,
            "cached_lengths": [s.seq_len for s in entries],
            "root_cached_lengths": [s.seq_len for s in root_entries],
        }


# ---------------------------------------------------------------------------
# ComfyUI Native OpenAI Model Manager (ModelPatcher + Coexistence + Qwen4/Generic)
# ---------------------------------------------------------------------------
def _extract_transformer_and_tokenizer(clip: Any) -> tuple[Any, Any, Any]:
    """Extract ``(clip_model, transformer, hf_tokenizer_or_none)`` from a ComfyUI ``CLIP`` wrapper."""
    csm = clip.cond_stage_model
    clip_model = None
    for attr in ("qwen4", "qwen35", "qwen3", "qwen25", "llama", "gemma", "mistral"):
        cand = getattr(csm, attr, None)
        if cand is not None and hasattr(cand, "transformer"):
            clip_model = cand
            break
    if clip_model is None:
        clip_name = getattr(csm, "clip", None)
        if isinstance(clip_name, str) and hasattr(csm, clip_name):
            clip_model = getattr(csm, clip_name)
    if clip_model is None:
        for attr in dir(csm):
            if attr.startswith("_"):
                continue
            cand = getattr(csm, attr, None)
            if hasattr(cand, "transformer"):
                clip_model = cand
                break
    if clip_model is None:
        raise OpenAIAPIError(500, "Loaded text encoder does not expose a generative transformer model.")
    transformer = clip_model.transformer

    tok_wrapper = clip.tokenizer
    hf_tok = None
    for attr in ("qwen4", "qwen35", "qwen3", "qwen25", "llama", "gemma", "mistral"):
        sub = getattr(tok_wrapper, attr, None)
        if sub is not None and hasattr(sub, "tokenizer"):
            hf_tok = sub.tokenizer
            break
    if hf_tok is None:
        clip_name = getattr(tok_wrapper, "clip", None)
        if isinstance(clip_name, str) and hasattr(tok_wrapper, clip_name):
            sub = getattr(tok_wrapper, clip_name)
            hf_tok = getattr(sub, "tokenizer", None)
    if hf_tok is None and hasattr(tok_wrapper, "tokenizer"):
        hf_tok = tok_wrapper.tokenizer
    return clip_model, transformer, hf_tok


def _is_qwen4_transformer(transformer: Any) -> bool:
    if isinstance(transformer, Qwen4):
        return True
    model = getattr(transformer, "model", None)
    return (
        model is not None
        and hasattr(model, "_borrow_resident_kv_cache")
        and hasattr(model, "_validate_whole_model_graph_eligibility")
        and hasattr(transformer, "logits")
        and hasattr(transformer, "sample_token")
    )


def _discover_mtp_sidecar(ckpt_path: str, explicit_mtp_path: Optional[str] = None) -> Optional[str]:
    """Locate an MTP sidecar safetensors file explicitly or next to ``ckpt_path``."""
    if explicit_mtp_path:
        path = os.path.expanduser(str(explicit_mtp_path).strip())
        if os.path.isfile(path):
            return path
        logger.warning("[OpenAI API] Configured --openai-mtp-path does not exist: %s", path)
        return None
    if not ckpt_path:
        return None
    ckpt_dir = os.path.dirname(os.path.abspath(ckpt_path))
    stem = os.path.splitext(os.path.basename(ckpt_path))[0]
    candidates: list[str] = []
    if ckpt_dir and os.path.isdir(ckpt_dir):
        candidates.extend(sorted(glob.glob(os.path.join(ckpt_dir, f"{stem}_mtp*.safetensors"))))
        candidates.append(os.path.join(ckpt_dir, "qwen4_mtp_nvfp4.safetensors"))
        parent_dir = os.path.dirname(ckpt_dir)
        if parent_dir and parent_dir != ckpt_dir:
            candidates.append(os.path.join(parent_dir, "qwen4_mtp_nvfp4.safetensors"))
    for cand in candidates:
        if os.path.isfile(cand) and os.path.abspath(cand) != os.path.abspath(ckpt_path):
            return cand
    return None


@dataclass
class _BatchRequest:
    requested_model: Optional[str]
    resolved_model_id: str
    kwargs: dict[str, Any]
    future: concurrent.futures.Future
    enqueued_at: float


@dataclass
class _ActiveBatchSlot:
    req: _BatchRequest
    slot_idx: int
    t0: float
    t_first: float
    prompt_tokens: int
    cached_tokens: int
    root_prefix_len: int
    prompt_keys: tuple[Any, ...]
    kv_pos: int
    next_pos: int
    max_tokens: int
    last_token_id: int
    generated_token_ids: list[int]
    committed_token_ids: list[int]
    do_sample: bool
    eff_temp: float
    top_p: float
    top_k: int
    min_p: float
    repetition_penalty: float
    presence_penalty: float
    penalize: bool
    penalty_mask: Optional[torch.Tensor]
    generator: Optional[torch.Generator]
    mask_tool_id: Optional[int]
    grammar_fsm: Optional[ToolCallGrammarFSM]
    parser: IncrementalStreamParser
    stop_seqs: list[str]
    started_in_thinking: bool
    parse_thinking: bool
    parse_tools: bool
    param_schemas: dict[str, dict[str, str]]
    disallow_tool_call: bool
    assistant_prefill: str
    on_event: Optional[Callable[[str, Any], None]]
    cancel_event: Optional[threading.Event]
    save_to_prefix_cache: bool
    interrupted_by_stop: bool = False
    interrupted_by_client: bool = False
    batch_size_peak: int = 1
    thinking_max_tokens: Optional[int] = None
    in_thinking: bool = False
    thinking_tokens_seen: int = 0
    thinking_cap_hit: bool = False


def _compute_model_fingerprint(model_id: str, ckpt_path: str = "") -> str:
    parts = [str(model_id or "")]
    if ckpt_path:
        p = Path(ckpt_path)
        parts.append(p.name)
        try:
            st = p.stat()
            parts.append(f"{st.st_size}:{st.st_mtime_ns}")
        except OSError:
            pass
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()[:24]


class OpenAIModelManager:
    """Manages ComfyUI text-encoder loading, prefix/vision caching, MTP, batching, and VRAM lifecycle hooks."""

    def __init__(
        self,
        *,
        prompt_server: Any = None,
        default_model: Optional[str] = None,
        max_seq_len: int = 28672,
        prefix_cache_slots: int = 8,
        prefix_cache_dir: Optional[str | Path] = None,
        prefix_cache_disk_mb: int = 2048,
        allow_remote_images: Optional[bool] = None,
        workflow_wait_timeout_s: float = WORKFLOW_WAIT_TIMEOUT_S,
        mtp_path: Optional[str] = None,
        mtp_mode: str = "auto",
        mtp_k: int = 3,
        max_batch_size: int = DEFAULT_MAX_BATCH_SIZE,
        batch_kv_cap: int = DEFAULT_BATCH_KV_CAP,
        batch_coalesce_ms: float = BATCH_COALESCE_MS,
    ) -> None:
        self.prompt_server = prompt_server
        self.default_model = default_model
        self.max_seq_len = max(64, int(max_seq_len))
        self.prefix_cache = HybridPrefixCache(
            max_slots=prefix_cache_slots,
            disk_dir=prefix_cache_dir,
            disk_max_mb=prefix_cache_disk_mb,
            model_fingerprint=_compute_model_fingerprint(default_model or ""),
        )
        self.vision_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        if allow_remote_images is None:
            allow_remote_images = os.environ.get("COMFY_OPENAI_ALLOW_REMOTE_IMAGES", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
        self.allow_remote_images = bool(allow_remote_images)
        self.workflow_wait_timeout_s = float(workflow_wait_timeout_s)

        self.mtp_path = mtp_path
        self.mtp_mode = str(mtp_mode or "auto").strip().lower()
        self.mtp_k = max(1, min(int(mtp_k), 4))
        self.max_batch_size = max(1, int(max_batch_size))
        self.batch_kv_cap = max(64, min(self.max_seq_len, int(batch_kv_cap)))
        self.batch_coalesce_ms = max(0.0, float(batch_coalesce_ms))

        self._lock = asyncio.Lock()
        self._state_lock = threading.RLock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="comfy-openai")

        self._sched_lock = threading.Lock()
        self._sched_cond = threading.Condition(self._sched_lock)
        self._pending: deque[_BatchRequest] = deque()
        self._deferred_single: deque[_BatchRequest] = deque()
        self._sched_stop = False
        self._sched_thread: Optional[threading.Thread] = None

        self._clip: Any = None
        self._clip_model: Any = None
        self._transformer: Any = None
        self._hf_tokenizer: Any = None
        self._loaded_model_id: Optional[str] = None
        self._loaded_ckpt_path: Optional[str] = None
        self._counters: Any = None
        self._stop_token_ids: set[int] = set()
        self._tool_call_token_id: Optional[int] = None
        self._close_tool_call_token_id: Optional[int] = None
        self._close_think_token_id: Optional[int] = None
        self._decode_skip_ids: frozenset[int] = frozenset()
        self._grammar_vocab: Optional[GrammarVocabIndex] = None
        self._case_groups = None
        self._mtp_loaded: bool = False
        self._mtp_loaded_path: Optional[str] = None
        self._mtp_load_attempted_key: Optional[tuple[int, str]] = None
        self._batched_kv_model: Any = None
        self._batched_buckets: tuple[int, ...] = ()
        self._effective_max_batch: int = 1
        self._effective_batch_kv_cap: int = self.batch_kv_cap
        self.active_batch_slots: int = 0
        self.batched_requests_total: int = 0
        self.batched_steps_total: int = 0
        self.batched_tokens_total: int = 0
        self._eviction_count: int = 0
        self._loading_self: bool = False
        self._callback_registered: bool = False

        comfy.model_management.register_memory_free_callback(self._on_memory_free)
        self._callback_registered = True

    def stop_scheduler(self) -> None:
        with self._sched_cond:
            self._sched_stop = True
            self._sched_cond.notify_all()
        thr = self._sched_thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=2.0)
        self._sched_thread = None

    def close(self) -> None:
        self.stop_scheduler()
        if self._callback_registered:
            comfy.model_management.unregister_memory_free_callback(self._on_memory_free)
            self._callback_registered = False
        self.prefix_cache.flush_to_disk()
        self.evict_vram_caches(clear_cpu_caches=True)
        self._executor.shutdown(wait=False)

    def _on_memory_free(self, device: Any, memory_required: float, keep_loaded: Any) -> int:
        """ComfyUI ``model_management.free_memory()`` callback.

        Immediately releases OpenAI VRAM prefix caches, ViT embedding caches, batched decode
        KV pools, and captured Qwen4 CUDA Graphs whenever ComfyUI reclaims memory for another
        workflow/model.
        """
        with self._state_lock:
            if self._loading_self:
                return 0
            clip = self._clip
            if clip is not None and keep_loaded:
                patcher = getattr(clip, "patcher", None)
                if patcher is not None:
                    for item in keep_loaded:
                        if item is patcher or getattr(item, "model", None) is patcher:
                            return 0
            return self.evict_vram_caches(device=device)

    def evict_vram_caches(self, *, device: Any = None, clear_cpu_caches: bool = False) -> int:
        """Release GPU VRAM held by OpenAI caches, batched KV pool, and CUDA Graphs.

        Under DynamicVRAM (``aimdo_enabled``) or GPU VRAM reclamation (``device.type == 'cuda'``),
        prefix and vision snapshots are kept/offloaded in CPU RAM (0 bytes VRAM) so post-diffusion
        agent turns retain warm KV cache hits instead of paying a cold prefill. Pass
        ``clear_cpu_caches=True`` on model switch or shutdown to drop all CPU snapshots as well.
        """
        with self._state_lock:
            preserve_cpu = (not clear_cpu_caches) and (
                bool(getattr(comfy.memory_management, "aimdo_enabled", False))
                or (device is not None and getattr(device, "type", None) == "cuda")
            )
            if preserve_cpu:
                evicted = self.prefix_cache.offload_to_cpu()
                for img_key, (v_emb, v_grid) in list(self.vision_cache.items()):
                    if v_emb.device.type != "cpu" or v_grid.device.type != "cpu":
                        self.vision_cache[img_key] = (
                            v_emb.detach().to(device="cpu", copy=True),
                            v_grid.detach().to(device="cpu", copy=True),
                        )
                        evicted += 1
            else:
                evicted = self.prefix_cache.clear()
                evicted += len(self.vision_cache)
                self.vision_cache.clear()
            if self._batched_kv_model is not None:
                self._batched_kv_model = None
                self._batched_buckets = ()
                self._effective_max_batch = 1
                evicted += 1

            transformer = self._transformer
            if transformer is not None:
                if hasattr(transformer, "persist_cuda_graphs"):
                    transformer.persist_cuda_graphs = False
                inner = getattr(transformer, "model", None)
                if inner is not None and hasattr(inner, "persist_cuda_graphs"):
                    inner.persist_cuda_graphs = False

            clip = self._clip
            if clip is not None:
                patcher = getattr(clip, "patcher", None)
                if patcher is not None:
                    evicted += comfy.model_management.invalidate_model_cuda_graphs(patcher.model)
            elif transformer is not None:
                evicted += comfy.model_management.invalidate_model_cuda_graphs(transformer)

            if evicted > 0:
                self._eviction_count += 1
                logger.info("OpenAI API evicted %d cached VRAM entries/graphs on memory pressure.", evicted)
            return evicted

    def attach_loaded_clip(self, model_id: str, clip: Any, ckpt_path: str = "") -> None:
        """Attach an already-loaded ComfyUI ``CLIP`` object (also used by unit tests)."""
        with self._state_lock:
            self.evict_vram_caches(clear_cpu_caches=True)
            self.prefix_cache.set_model_fingerprint(_compute_model_fingerprint(model_id, ckpt_path))
            clip_model, transformer, hf_tok = _extract_transformer_and_tokenizer(clip)
            self._clip = clip
            self._clip_model = clip_model
            self._transformer = transformer
            self._hf_tokenizer = hf_tok
            self._loaded_model_id = model_id
            self._loaded_ckpt_path = ckpt_path
            self._grammar_vocab = None
            self._case_groups = None
            self._mtp_loaded = getattr(transformer, "mtp", None) is not None
            self._mtp_loaded_path = None
            self._mtp_load_attempted_key = None
            self._counters = attach_qwen4_execution_counters(transformer) if _is_qwen4_transformer(transformer) else None

            stop_ids: set[int] = set()
            cfg = getattr(getattr(transformer, "model", None), "config", None)
            if cfg is not None and getattr(cfg, "stop_tokens", None):
                stop_ids.update(int(x) for x in cfg.stop_tokens)

            self._tool_call_token_id = None
            self._close_tool_call_token_id = None
            self._close_think_token_id = None
            self._decode_skip_ids = frozenset()
            if hf_tok is not None and hasattr(hf_tok, "get_vocab"):
                vocab = hf_tok.get_vocab()
                self._tool_call_token_id = vocab.get("<tool_call>")
                self._close_tool_call_token_id = vocab.get("</tool_call>")
                self._close_think_token_id = vocab.get("</think>")
                keep_struct = {
                    vocab[t]
                    for t in ("<think>", "</think>", "<tool_call>", "</tool_call>")
                    if t in vocab
                }
                all_special = set(getattr(hf_tok, "all_special_ids", []) or [])
                self._decode_skip_ids = frozenset(all_special - keep_struct)
                for tok_str in ("<|im_end|>", "<|endoftext|>"):
                    if tok_str in vocab:
                        stop_ids.add(int(vocab[tok_str]))
            self._stop_token_ids = stop_ids

    def _maybe_load_mtp_sidecar(self, device: torch.device, exec_dtype: torch.dtype) -> bool:
        """Load native ``mtp.*`` sidecar weights onto ``qwen4.mtp`` if available."""
        with self._state_lock:
            qwen4 = self._transformer
            if qwen4 is None or not _is_qwen4_transformer(qwen4):
                return False
            if getattr(qwen4, "mtp", None) is not None:
                self._mtp_loaded = True
                return True
            if self.mtp_mode in ("off", "0", "false", "none"):
                return False
            attempt_key = (id(qwen4), str(self._loaded_ckpt_path or ""))
            if self._mtp_load_attempted_key == attempt_key:
                return self._mtp_loaded
            self._mtp_load_attempted_key = attempt_key

            sidecar_path = _discover_mtp_sidecar(self._loaded_ckpt_path or "", self.mtp_path)
            if not sidecar_path:
                return False
            try:
                from safetensors.torch import load_file as safetensors_load_file

                t_m = time.perf_counter()
                cfg = qwen4.model.config
                ops = comfy.ops.mixed_precision_ops({}, exec_dtype, full_precision_mm=True)
                mtp_mod = Qwen4MTPHead(cfg, device="cpu", dtype=exec_dtype, ops=ops)
                raw_sd = safetensors_load_file(sidecar_path)
                mtp_sd = {k[4:]: v for k, v in raw_sd.items() if k.startswith("mtp.")}
                if not mtp_sd:
                    mtp_sd = raw_sd
                mtp_mod.load_state_dict(mtp_sd, strict=True, assign=True)
                mtp_mod.to(device=device).eval()
                for m in mtp_mod.modules():
                    if isinstance(m, comfy.ops.MixedPrecisionOp) and not isinstance(
                        m, getattr(ops, "MoEExperts", ())
                    ):
                        m.comfy_gemv_optimized = True
                        if getattr(m, "_combined_linear", None) is not None:
                            m._combined_linear.comfy_gemv_optimized = True
                qwen4.mtp = mtp_mod
                self._mtp_loaded = True
                self._mtp_loaded_path = sidecar_path
                logger.info(
                    "OpenAI API loaded native Qwen4MTPHead sidecar %s in %.2fs (mode=%s, k=%d)",
                    os.path.basename(sidecar_path),
                    time.perf_counter() - t_m,
                    self.mtp_mode,
                    self.mtp_k,
                )
                return True
            except Exception as exc:
                logger.warning("OpenAI API failed to load MTP sidecar %s: %s", sidecar_path, exc)
                return False

    def _resolve_mtp_request(self, mtp_opt: Any) -> tuple[int, bool, str]:
        """Return ``(draft_k, is_adaptive_auto, mode_label)`` for the current request."""
        if not self._mtp_loaded:
            return 0, False, "off"
        val = self.mtp_mode if mtp_opt is None else mtp_opt
        if val is False:
            return 0, False, "off"
        if val is True:
            k = max(1, min(self.mtp_k, 4))
            return k, False, f"k{k}"
        if isinstance(val, int):
            k = max(0, min(int(val), 4))
            return k, False, (f"k{k}" if k > 0 else "off")
        s = str(val).strip().lower()
        if s in ("", "off", "false", "none", "0"):
            return 0, False, "off"
        if s == "auto":
            k = max(1, min(self.mtp_k, 4))
            return k, True, f"auto(k{k})"
        if s in ("1", "k1", "true"):
            return 1, False, "k1"
        if s in ("2", "k2"):
            return 2, False, "k2"
        if s in ("3", "k3"):
            return 3, False, "k3"
        if s in ("4", "k4"):
            return 4, False, "k4"
        k = max(1, min(self.mtp_k, 4))
        return k, True, f"auto(k{k})"

    def batched_stats(self) -> dict[str, Any]:
        qwen4 = self._transformer
        buckets_captured = (
            sorted(getattr(getattr(qwen4, "model", None), "_batched_whole_graphs", {}).keys())
            if qwen4 is not None
            else []
        )
        return {
            "enabled": self.max_batch_size > 1,
            "pool_allocated": self._batched_kv_model is not None,
            "configured_max_batch": self.max_batch_size,
            "effective_max_batch": self._effective_max_batch,
            "batch_kv_cap": self._effective_batch_kv_cap,
            "buckets_available": list(self._batched_buckets),
            "buckets_captured": buckets_captured,
            "active_slots": self.active_batch_slots,
            "batched_requests_total": self.batched_requests_total,
            "batched_steps_total": self.batched_steps_total,
            "batched_tokens_total": self.batched_tokens_total,
        }

    def list_available_models(self) -> list[dict[str, Any]]:
        now = int(time.time())
        seen: set[str] = set()
        models: list[dict[str, Any]] = []
        if self._loaded_model_id:
            seen.add(self._loaded_model_id)
            models.append(
                {
                    "id": self._loaded_model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "comfyui",
                    "loaded": True,
                }
            )
        try:
            filenames = folder_paths.get_filename_list("text_encoders")
        except Exception:
            filenames = []
        for fname in filenames:
            if fname in seen:
                continue
            seen.add(fname)
            models.append(
                {
                    "id": fname,
                    "object": "model",
                    "created": now,
                    "owned_by": "comfyui",
                    "loaded": False,
                }
            )
        return models

    def resolve_model_path(self, requested_model: Optional[str]) -> tuple[str, Optional[str]]:
        """Resolve ``requested_model`` into ``(model_id, ckpt_path_or_none_if_already_loaded)``."""
        req = (requested_model or "").strip()
        if not req or req == "default":
            if self._loaded_model_id:
                return self._loaded_model_id, self._loaded_ckpt_path
            if self.default_model:
                req = self.default_model
            else:
                try:
                    available = folder_paths.get_filename_list("text_encoders")
                except Exception:
                    available = []
                if len(available) == 1:
                    req = available[0]
                elif len(available) > 1:
                    raise OpenAIAPIError(
                        400,
                        "Multiple text_encoders are installed; specify 'model' in the request or set --openai-default-model.",
                    )
                else:
                    raise OpenAIAPIError(
                        404,
                        "No text_encoders checkpoints found in models/text_encoders/.",
                    )

        if self._loaded_model_id and req in (
            self._loaded_model_id,
            os.path.basename(self._loaded_model_id),
            os.path.splitext(os.path.basename(self._loaded_model_id))[0],
        ):
            return self._loaded_model_id, self._loaded_ckpt_path

        # Reject path traversal outside registered text_encoders folders
        if ".." in req.replace("\\", "/").split("/"):
            raise OpenAIAPIError(400, f"Invalid model identifier: {req!r}")

        if self.default_model and req == self.default_model and os.path.isfile(self.default_model):
            return os.path.basename(self.default_model), self.default_model

        full_path = folder_paths.get_full_path("text_encoders", req)
        if full_path is not None and os.path.isfile(full_path):
            return req, full_path

        # Match by filename stem if user omitted .safetensors/.gguf extension
        try:
            candidates = folder_paths.get_filename_list("text_encoders")
        except Exception:
            candidates = []
        for cand in candidates:
            stem = os.path.splitext(os.path.basename(cand))[0]
            if cand == req or os.path.basename(cand) == req or stem == req:
                resolved = folder_paths.get_full_path("text_encoders", cand)
                if resolved and os.path.isfile(resolved):
                    return cand, resolved

        raise OpenAIAPIError(404, f"Model {req!r} not found in models/text_encoders/.", code="model_not_found")

    def ensure_model_loaded(self, requested_model: Optional[str]) -> str:
        """Load the requested model via ``comfy.sd.load_clip`` and move it to GPU via ``model_management``."""
        model_id, ckpt_path = self.resolve_model_path(requested_model)
        with self._state_lock:
            if self._clip is None or self._loaded_model_id != model_id:
                if not ckpt_path:
                    raise OpenAIAPIError(404, f"Model {model_id!r} checkpoint path could not be resolved.")
                t0 = time.perf_counter()
                clip_type = (
                    comfy.sd.CLIPType.QWEN4
                    if "qwen4" in os.path.basename(ckpt_path).lower()
                    else comfy.sd.CLIPType.STABLE_DIFFUSION
                )
                load_opts = {"graph_block_group_size": 4} if clip_type == comfy.sd.CLIPType.QWEN4 else {}
                clip = comfy.sd.load_clip(
                    ckpt_paths=[ckpt_path],
                    embedding_directory=folder_paths.get_folder_paths("embeddings"),
                    clip_type=clip_type,
                    model_options=load_opts,
                )
                self.attach_loaded_clip(model_id, clip, ckpt_path=ckpt_path)
                logger.info("OpenAI API loaded %s in %.2fs", model_id, time.perf_counter() - t0)

            clip = self._clip
            patcher = getattr(clip, "patcher", None)
            if patcher is not None:
                already_loaded = False
                is_dyn = bool(callable(getattr(patcher, "is_dynamic", None)) and patcher.is_dynamic())
                if is_dyn:
                    # Reclaim VRAM from any non-LLM (diffusion/VAE/CLIP) models left resident after
                    # a workflow run: DynamicVRAM reports near-zero static model_size(), so
                    # load_models_gpu([patcher]) will not evict them and Qwen4's CLOCK expert slabs
                    # can starve with negative available memory.
                    other_loaded = [
                        m for m in list(comfy.model_management.current_loaded_models)
                        if m.model is not patcher
                    ]
                    if other_loaded:
                        self._loading_self = True
                        try:
                            for m in other_loaded:
                                try:
                                    m.model_unload()
                                except Exception:
                                    pass
                                try:
                                    comfy.model_management.current_loaded_models.remove(m)
                                except ValueError:
                                    pass
                            comfy.model_management.soft_empty_cache()
                        finally:
                            self._loading_self = False
                for loaded in comfy.model_management.current_loaded_models:
                    if loaded.model is patcher and (
                        loaded.model_offloaded_memory() == 0
                        or (is_dyn and loaded.model_loaded_memory() > 0)
                    ):
                        loaded.currently_used = True
                        already_loaded = True
                        break
                if not already_loaded:
                    self._loading_self = True
                    try:
                        comfy.model_management.load_models_gpu([patcher])
                    finally:
                        self._loading_self = False
            return model_id

    def _is_comfy_prompt_running(self) -> bool:
        if getattr(comfy.model_management, "is_unloading_models", lambda: False)():
            return True
        ps = self.prompt_server
        if ps is None or not hasattr(ps, "prompt_queue"):
            return False
        try:
            running, _ = ps.prompt_queue.get_current_queue_volatile()
            return bool(running)
        except Exception:
            return False

    def _wait_for_comfy_idle_sync(
        self,
        *,
        timeout_s: Optional[float] = None,
        sync_device: Optional[torch.device] = None,
    ) -> bool:
        """Cooperatively yield GPU access while a ComfyUI ``/prompt`` workflow executes."""
        if not self._is_comfy_prompt_running():
            return False
        if sync_device is not None and getattr(sync_device, "type", None) == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(sync_device)
        limit = self.workflow_wait_timeout_s if timeout_s is None else float(timeout_s)
        deadline = time.monotonic() + max(0.0, limit)
        while self._is_comfy_prompt_running():
            if time.monotonic() >= deadline:
                raise OpenAIAPIError(
                    503,
                    "ComfyUI is currently executing a workflow on the GPU. Please retry shortly.",
                    err_type="server_error",
                    code="server_busy",
                )
            time.sleep(WORKFLOW_POLL_INTERVAL_S)
        return True

    async def wait_for_comfy_idle(self) -> None:
        """Wait cooperatively while a ComfyUI workflow is actively running on the GPU."""
        if not self._is_comfy_prompt_running():
            return
        deadline = time.monotonic() + max(0.0, self.workflow_wait_timeout_s)
        while self._is_comfy_prompt_running():
            if time.monotonic() >= deadline:
                raise OpenAIAPIError(
                    503,
                    "ComfyUI is currently executing a workflow on the GPU. Please retry shortly.",
                    err_type="server_error",
                    code="server_busy",
                )
            await asyncio.sleep(WORKFLOW_POLL_INTERVAL_S)

    def _active_device_and_dtype(self) -> tuple[torch.device, torch.dtype]:
        qwen4 = self._transformer
        patcher = getattr(self._clip, "patcher", None)
        device = (
            patcher.load_device
            if patcher is not None and getattr(patcher, "load_device", None) is not None
            else next(qwen4.parameters()).device
        )
        exec_dtype = generate_dtype(device) if device.type == "cuda" else next(qwen4.parameters()).dtype
        return device, exec_dtype

    @staticmethod
    def _estimate_batch_slot_bytes(cfg: Any, kv_cap: int, exec_dtype: torch.dtype) -> int:
        elem_b = 2 if exec_dtype in (torch.bfloat16, torch.float16) else 4
        n_qsa = sum(1 for t in cfg.layer_types if t != "linear_attention")
        n_gdn = sum(1 for t in cfg.layer_types if t == "linear_attention")
        qsa_kv = n_qsa * 2 * int(cfg.num_key_value_heads) * int(kv_cap) * int(cfg.head_dim) * elem_b
        qsa_idx = 0
        if int(cfg.indexer_head_dim) > 0 and int(cfg.indexer_compress_ratio) > 1:
            qsa_idx = n_qsa * (
                int(kv_cap) * int(cfg.indexer_head_dim) * elem_b
                + max(1, int(kv_cap) // int(cfg.indexer_compress_ratio)) * int(cfg.indexer_head_dim) * elem_b
                + 3 * int(kv_cap) * 8
            )
        conv_dim = (
            int(cfg.linear_num_key_heads) * int(cfg.linear_key_head_dim) * 2
            + int(cfg.linear_num_value_heads) * int(cfg.linear_value_head_dim)
        )
        gdn_rec = n_gdn * int(cfg.linear_num_value_heads) * int(cfg.linear_key_head_dim) * int(cfg.linear_value_head_dim) * 4
        gdn_conv = n_gdn * conv_dim * max(1, int(cfg.conv_kernel_size) - 1) * elem_b
        ple_b = 0
        if int(cfg.ple_layer_idx) >= 0:
            hist_len = max(1, (int(cfg.ple_conv_kernel_size) - 1) * int(cfg.ngram_size))
            ple_b = int(cfg.hc_count) * int(cfg.hidden_size) * hist_len * elem_b
        return qsa_kv + qsa_idx + gdn_rec + gdn_conv + ple_b

    def _ensure_batched_pool(self, device: torch.device, exec_dtype: torch.dtype) -> bool:
        """Lazily allocate a VRAM-safe persistent batched KV/GDN/PLE pool for Qwen4."""
        qwen4 = self._transformer
        if (
            self.max_batch_size <= 1
            or qwen4 is None
            or not _is_qwen4_transformer(qwen4)
            or not hasattr(qwen4.model, "get_batched_kv_cache")
            or not hasattr(qwen4.model, "_run_batched_decode_step")
        ):
            return False
        cfg = qwen4.model.config
        kv_mode = str(getattr(cfg, "kv_cache_mode", "bf16"))
        if kv_mode == "int8_sink5":
            return False
        has_slab_fn = getattr(qwen4.model, "_has_st16_slab_layers", None)
        if callable(has_slab_fn) and has_slab_fn():
            return False

        if self._batched_kv_model is not None and self._batched_buckets:
            return True

        eff_kv_cap = min(self.batch_kv_cap, self.max_seq_len)
        allowed_buckets = [b for b in ALL_BATCH_BUCKETS if b <= self.max_batch_size]
        if not allowed_buckets:
            return False

        if device.type == "cuda":
            try:
                free_vram = int(comfy.model_management.get_free_memory(device))
            except Exception:
                free_vram = 0
            usable = free_vram - MIN_BATCH_FREE_VRAM_RESERVE_BYTES
            slot_bytes = max(1, self._estimate_batch_slot_bytes(cfg, eff_kv_cap, exec_dtype))
            # Reserve ~512 MiB for batched static buffers and CUDA graph overhead.
            max_fit = (usable - 512 * 1024 * 1024) // slot_bytes
            allowed_buckets = [b for b in allowed_buckets if b <= max_fit]
            if not allowed_buckets:
                logger.info(
                    "OpenAI API skipping batched KV pool (free VRAM %.2f GiB, slot %.2f GiB); using single-stream path.",
                    free_vram / (1024**3),
                    slot_bytes / (1024**3),
                )
                return False

        eff_max_batch = max(allowed_buckets)
        with self._state_lock:
            self._batched_kv_model = qwen4.model.get_batched_kv_cache(
                eff_max_batch, eff_kv_cap, device, exec_dtype, kv_mode=kv_mode
            )
            self._batched_buckets = tuple(allowed_buckets)
            self._effective_max_batch = eff_max_batch
            self._effective_batch_kv_cap = eff_kv_cap
        logger.info(
            "OpenAI API initialized batched KV pool (max_batch=%d, buckets=%s, kv_cap=%d, device=%s).",
            eff_max_batch,
            list(self._batched_buckets),
            eff_kv_cap,
            device,
        )
        return True

    def _pick_batch_bucket(self, needed: int) -> int:
        for b in self._batched_buckets:
            if b >= needed:
                return b
        return self._batched_buckets[-1]

    def _start_scheduler_if_needed(self) -> None:
        with self._sched_cond:
            if self._sched_thread is not None and self._sched_thread.is_alive():
                return
            self._sched_stop = False
            self._sched_thread = threading.Thread(
                target=self._scheduler_loop,
                name="comfy-openai-sched",
                daemon=True,
            )
            self._sched_thread.start()

    def submit_request(self, *, requested_model: Optional[str], **kwargs: Any) -> concurrent.futures.Future:
        """Enqueue a generation request onto the GPU continuous-batching scheduler."""
        resolved_model_id, _ = self.resolve_model_path(requested_model)
        self._start_scheduler_if_needed()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        req = _BatchRequest(
            requested_model=requested_model,
            resolved_model_id=resolved_model_id,
            kwargs=kwargs,
            future=fut,
            enqueued_at=time.perf_counter(),
        )
        with self._sched_cond:
            self._pending.append(req)
            self._sched_cond.notify()
        return fut

    def _copy_b1_to_batch_slot(
        self,
        cache1: Any,
        slot_idx: int,
        seq_len: int,
        batched_kv_model: Optional[Any] = None,
    ) -> None:
        b = int(slot_idx)
        L = int(seq_len)
        b_pool = batched_kv_model if batched_kv_model is not None else self._batched_kv_model
        for kv1, kvb in zip(cache1.caches, b_pool.caches):
            if isinstance(kv1, Qwen4LinearKV):
                kvb.conv_state[b : b + 1].copy_(kv1.conv_state)
                kvb.recurrent_state[b : b + 1].copy_(kv1.recurrent_state)
            elif isinstance(kv1, QSAKVCache):
                kvb.key[b : b + 1, :, :L].copy_(kv1.key[:, :, :L])
                kvb.value[b : b + 1, :, :L].copy_(kv1.value[:, :, :L])
                if kv1.k_raw is not None and kvb.k_raw is not None:
                    kvb.k_raw[b : b + 1, :L].copy_(kv1.k_raw[:, :L])
                if kv1.pos_raw is not None and kvb.pos_raw is not None and kvb.pos_raw.ndim == 3:
                    kvb.pos_raw[b, :, :L].copy_(kv1.pos_raw[:, :L])
                if kv1.k_pool is not None and kvb.k_pool is not None and kv1.compress_ratio > 1:
                    n_pools = L // kv1.compress_ratio
                    if n_pools > 0:
                        kvb.k_pool[b : b + 1, :n_pools].copy_(kv1.k_pool[:, :n_pools])
                    if hasattr(kvb, "_batched_pool_built") and b < len(kvb._batched_pool_built):
                        kvb._batched_pool_built[b] = n_pools
        if getattr(cache1, "extra_caches", None) and getattr(b_pool, "extra_caches", None):
            ple1 = cache1.extra_caches[0]
            pleb = b_pool.extra_caches[0]
            if isinstance(ple1, PLEState) and isinstance(pleb, PLEState):
                pleb.conv_state[b : b + 1].copy_(ple1.conv_state)
                while len(pleb.token_histories) <= b:
                    pleb.token_histories.append([])
                pleb.token_histories[b] = list(ple1.token_history)

    def _move_batch_slot(
        self,
        src_idx: int,
        dst_idx: int,
        seq_len: int,
        batched_kv_model: Optional[Any] = None,
    ) -> None:
        s, d, L = int(src_idx), int(dst_idx), int(seq_len)
        if s == d:
            return
        b_pool = batched_kv_model if batched_kv_model is not None else self._batched_kv_model
        for kvb in b_pool.caches:
            if isinstance(kvb, Qwen4LinearKV):
                kvb.conv_state[d : d + 1].copy_(kvb.conv_state[s : s + 1])
                kvb.recurrent_state[d : d + 1].copy_(kvb.recurrent_state[s : s + 1])
            elif isinstance(kvb, QSAKVCache):
                kvb.key[d : d + 1, :, :L].copy_(kvb.key[s : s + 1, :, :L])
                kvb.value[d : d + 1, :, :L].copy_(kvb.value[s : s + 1, :, :L])
                if kvb.k_raw is not None:
                    kvb.k_raw[d : d + 1, :L].copy_(kvb.k_raw[s : s + 1, :L])
                if kvb.pos_raw is not None and kvb.pos_raw.ndim == 3:
                    kvb.pos_raw[d, :, :L].copy_(kvb.pos_raw[s, :, :L])
                if kvb.k_pool is not None and kvb.compress_ratio > 1:
                    pb = getattr(kvb, "_batched_pool_built", None)
                    n_built = int(pb[s]) if (pb is not None and s < len(pb)) else (L // kvb.compress_ratio)
                    if n_built > 0:
                        kvb.k_pool[d : d + 1, :n_built].copy_(kvb.k_pool[s : s + 1, :n_built])
                    if pb is not None and d < len(pb):
                        pb[d] = n_built
        if getattr(b_pool, "extra_caches", None):
            pleb = b_pool.extra_caches[0]
            if isinstance(pleb, PLEState):
                pleb.conv_state[d : d + 1].copy_(pleb.conv_state[s : s + 1])
                pleb.token_histories[d] = list(pleb.token_histories[s])

    def _finalize_batch_slot(
        self,
        sl: _ActiveBatchSlot,
        model_id: str,
        exec_dtype: torch.dtype,
        *,
        save_post_cache: bool = True,
        batched_kv_model: Optional[Any] = None,
    ) -> None:
        t_end = time.perf_counter()
        b_pool = batched_kv_model if batched_kv_model is not None else self._batched_kv_model
        if (
            save_post_cache
            and sl.save_to_prefix_cache
            and self.prefix_cache.max_slots > 0
            and b_pool is not None
            and self._batched_kv_model is b_pool
            and not sl.interrupted_by_client
            and len(sl.committed_token_ids) > 0
            and sl.kv_pos == sl.prompt_tokens + len(sl.committed_token_ids)
        ):
            self._transformer.model.sync_batched_slot_k_pools(
                b_pool, sl.slot_idx, sl.kv_pos, exec_dtype
            )
            full_keys = sl.prompt_keys + tuple(sl.committed_token_ids)
            self.prefix_cache.save(full_keys, b_pool, slot_idx=sl.slot_idx)

        hit_eos = bool(sl.generated_token_ids and sl.generated_token_ids[-1] in self._stop_token_ids)
        clean_ids = [t for t in sl.generated_token_ids if t not in self._stop_token_ids]
        full_decoded = sl.assistant_prefill + self._decode_ids(clean_ids)

        if (sl.on_event is not None or sl.parser.logprobs is not None) and not sl.interrupted_by_client:
            evs = sl.parser.feed(full_decoded, final=True)
            if sl.on_event is not None:
                for kind, payload in evs:
                    sl.on_event(kind, payload)

        final_parser = IncrementalStreamParser(
            started_in_thinking=sl.started_in_thinking,
            parse_thinking=sl.parse_thinking,
            parse_tools=sl.parse_tools and not sl.disallow_tool_call,
            param_schemas=sl.param_schemas,
            stop_seqs=sl.stop_seqs,
        )
        final_events = final_parser.feed(full_decoded, final=True)
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for kind, payload in final_events:
            if kind == "reasoning_content":
                reasoning_parts.append(str(payload))
            elif kind == "content":
                content_parts.append(str(payload))
            elif kind == "tool_call":
                tool_calls.append(
                    {
                        "id": payload["id"],
                        "type": "function",
                        "function": payload["function"],
                    }
                )

        reasoning_text = "".join(reasoning_parts)
        content_text = "".join(content_parts)
        if tool_calls and not content_text.strip():
            content_text = ""

        n_comp = len(sl.generated_token_ids)
        reasoning_tokens = 0
        if reasoning_text and self._hf_tokenizer is not None:
            try:
                reasoning_tokens = len(self._hf_tokenizer.encode(reasoning_text, add_special_tokens=False))
            except Exception:
                reasoning_tokens = 0

        stopped_by_seq = sl.interrupted_by_stop or sl.parser.stopped or final_parser.stopped
        if tool_calls:
            finish_reason = "tool_calls"
        elif stopped_by_seq or hit_eos:
            finish_reason = "stop"
        elif n_comp >= sl.max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        ttft_s = max(sl.t_first - sl.t0, 1e-6)
        decode_s = max(t_end - sl.t_first, 1e-6)
        total_s = max(t_end - sl.t0, 1e-6)
        decode_tok_s = ((n_comp - 1) / decode_s) if n_comp > 1 else (n_comp / total_s)

        res = {
            "content": content_text,
            "reasoning_content": reasoning_text,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": sl.prompt_tokens,
                "completion_tokens": n_comp,
                "total_tokens": sl.prompt_tokens + n_comp,
                "prompt_tokens_details": {"cached_tokens": sl.cached_tokens},
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
            "timings": {
                "ttft_s": round(ttft_s, 4),
                "decode_s": round(decode_s, 4),
                "decode_tok_s": round(decode_tok_s, 2),
                "total_s": round(total_s, 4),
                "cached_tokens": sl.cached_tokens,
                "suffix_tokens": sl.prompt_tokens - sl.cached_tokens,
                "root_prefix_tokens": sl.root_prefix_len,
                "batched": True,
                "batch_size_peak": sl.batch_size_peak,
                "slab_graph_used": False,
                "mtp_mode": "batched",
                "mtp_steps": 0,
                "mtp_tau": 1.0,
                "thinking_cap_hit": sl.thinking_cap_hit,
                "thinking_max_tokens": sl.thinking_max_tokens,
            },
        }
        if sl.parser.logprobs is not None:
            res["logprobs"] = {"content": sl.parser.logprobs.content if content_text else []}
        if not sl.req.future.done():
            sl.req.future.set_result((model_id, res))

    def _prefill_into_batch_slot(
        self,
        req: _BatchRequest,
        slot_idx: int,
        model_id: str,
        device: torch.device,
        exec_dtype: torch.dtype,
        batched_kv_model: Any,
    ) -> Optional[_ActiveBatchSlot]:
        """Prefill one request on the B=1 cache (reusing HybridPrefixCache) and copy into ``slot_idx``."""
        kw = req.kwargs
        t0 = req.enqueued_at
        qwen4 = self._transformer
        cfg = qwen4.model.config

        prompt_text = kw["prompt_text"]
        images = kw.get("images", [])
        max_tokens = int(kw["max_tokens"])
        temperature = float(kw["temperature"])
        top_p = float(kw["top_p"])
        top_k = int(kw["top_k"])
        min_p = float(kw["min_p"])
        repetition_penalty = validate_repetition_penalty(float(kw["repetition_penalty"]))
        presence_penalty = float(kw["presence_penalty"])
        seed = int(kw["seed"])
        stop_seqs = list(kw.get("stop_seqs") or [])
        started_in_thinking = bool(kw.get("started_in_thinking", False))
        parse_thinking = bool(kw.get("parse_thinking", True))
        parse_tools = bool(kw.get("parse_tools", False))
        param_schemas = dict(kw.get("param_schemas") or {})
        disallow_tool_call = bool(kw.get("disallow_tool_call", False))
        assistant_prefill = str(kw.get("assistant_prefill") or "")
        on_event = kw.get("on_event")
        cancel_event = kw.get("cancel_event")
        save_to_prefix_cache = bool(kw.get("save_to_prefix_cache", True))
        root_prefix_text = str(kw.get("root_prefix_text") or "")
        tool_call_grammar = bool(kw.get("tool_call_grammar", False))
        raw_tmt = kw.get("thinking_max_tokens")
        think_cap = int(raw_tmt) if (raw_tmt is not None and int(raw_tmt) > 0) else None

        embeds, position_ids, initial_input_ids, prompt_keys, embeds_info = self._prepare_qwen4_inputs(
            prompt_text, images, device, exec_dtype
        )
        prompt_tokens = int(embeds.shape[1])
        if prompt_tokens >= self.max_seq_len:
            raise OpenAIAPIError(
                400,
                f"Prompt length ({prompt_tokens} tokens) exceeds max sequence capacity ({self.max_seq_len}).",
            )
        eff_kv_cap = self._effective_batch_kv_cap
        if prompt_tokens + max_tokens > eff_kv_cap or prompt_tokens >= eff_kv_cap - 1:
            del embeds, position_ids
            self._deferred_single.append(req)
            return None

        kv_mode = str(getattr(cfg, "kv_cache_mode", "bf16"))
        b1_cap = self.max_seq_len if device.type == "cuda" else min(self.max_seq_len, max(prompt_tokens + max_tokens + 64, 512))
        cache1 = qwen4.model._borrow_resident_kv_cache(1, b1_cap, device, exec_dtype, kv_mode=kv_mode)
        past_key_values = cache1.caches
        ple_state = cache1.extra_caches[0] if (cfg.ple_layer_idx >= 0 and cache1.extra_caches) else None

        cached_tokens = 0
        snap = self.prefix_cache.lookup(prompt_keys) if (save_to_prefix_cache and self.prefix_cache.max_slots > 0) else None
        if snap is not None and snap.seq_len < prompt_tokens:
            cached_tokens, _ = self.prefix_cache.restore_into(snap, cache1)

        root_prefix_len = 0
        if (
            save_to_prefix_cache
            and self.prefix_cache.max_slots > 0
            and root_prefix_text
            and prompt_text.startswith(root_prefix_text)
        ):
            r_tok_dict = self._clip.tokenize(root_prefix_text, skip_template=True, min_length=1)
            r_tokens = next(iter(r_tok_dict.values())) if isinstance(r_tok_dict, dict) else r_tok_dict
            root_ids = tuple(int(t[0]) for t in r_tokens[0] if isinstance(t[0], int))
            if 8 <= len(root_ids) < prompt_tokens and prompt_keys[: len(root_ids)] == root_ids:
                root_prefix_len = len(root_ids)
        need_root_snap = root_prefix_len > cached_tokens and root_prefix_len < prompt_tokens

        x_last: Optional[torch.Tensor] = None
        c0 = cached_tokens
        prefill_cancelled = False
        while c0 < prompt_tokens:
            if cancel_event is not None and cancel_event.is_set():
                prefill_cancelled = True
                break
            c1 = min(prompt_tokens, c0 + PREFILL_CHUNK_SIZE)
            if need_root_snap and c0 < root_prefix_len < c1:
                c1 = root_prefix_len
            chunk_embeds = embeds[:, c0:c1, :]
            chunk_pos = self._slice_pos_ids(position_ids, c0, c1)
            chunk_ids = initial_input_ids[:, c0:c1] if initial_input_ids is not None else None
            x_chunk, _, past_key_values = qwen4.prefill(
                chunk_embeds,
                past_key_values,
                position_ids=chunk_pos,
                input_ids=chunk_ids,
                ple_state=ple_state,
                embeds_info=embeds_info if (c0 == 0 and embeds_info) else None,
            )
            x_last = x_chunk[:, -1:, :]
            c0 = c1
            if need_root_snap and c0 == root_prefix_len:
                self.prefix_cache.save(prompt_keys[:root_prefix_len], cache1, is_root=True)
                need_root_snap = False

        if prefill_cancelled or c0 != prompt_tokens:
            x_last = None

        if save_to_prefix_cache and self.prefix_cache.max_slots > 0 and prompt_tokens >= 8 and x_last is not None:
            self.prefix_cache.save(prompt_keys, cache1)

        next_pos = int(position_ids[..., -1].max()) + 1
        del embeds, position_ids

        do_sample = temperature > 1e-6
        eff_temp = max(float(temperature), 1e-5)
        penalize = penalty_active(repetition_penalty, presence_penalty)
        penalty_mask: Optional[torch.Tensor] = None
        generator = None
        if do_sample:
            generator = torch.Generator(device=device)
            generator.manual_seed(seed)

        mask_tool_id = self._tool_call_token_id if disallow_tool_call else None
        grammar_fsm: Optional[ToolCallGrammarFSM] = None
        if tool_call_grammar and parse_tools and not disallow_tool_call and param_schemas:
            gvocab = self._get_grammar_vocab()
            if gvocab is not None:
                grammar_fsm = ToolCallGrammarFSM(
                    gvocab,
                    param_schemas,
                    self._tool_call_token_id,
                    self._close_tool_call_token_id,
                    assistant_prefill=assistant_prefill,
                )

        parser = IncrementalStreamParser(
            started_in_thinking=started_in_thinking,
            stop_seqs=stop_seqs,
            parse_thinking=parse_thinking,
            parse_tools=parse_tools,
            param_schemas=param_schemas,
        )

        if kw.get("top_logprobs") is not None:
            parser.logprobs = _TokenLogprobs(self._hf_tokenizer or self._clip, kw["top_logprobs"], assistant_prefill)

        if x_last is None:
            sl = _ActiveBatchSlot(
                req=req,
                slot_idx=slot_idx,
                t0=t0,
                t_first=time.perf_counter(),
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                root_prefix_len=root_prefix_len,
                prompt_keys=prompt_keys,
                kv_pos=prompt_tokens,
                next_pos=next_pos,
                max_tokens=max_tokens,
                last_token_id=0,
                generated_token_ids=[],
                committed_token_ids=[],
                do_sample=do_sample,
                eff_temp=eff_temp,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                penalize=penalize,
                penalty_mask=None,
                generator=generator,
                mask_tool_id=mask_tool_id,
                grammar_fsm=grammar_fsm,
                parser=parser,
                stop_seqs=stop_seqs,
                started_in_thinking=started_in_thinking,
                parse_thinking=parse_thinking,
                parse_tools=parse_tools,
                param_schemas=param_schemas,
                disallow_tool_call=disallow_tool_call,
                assistant_prefill=assistant_prefill,
                on_event=on_event,
                cancel_event=cancel_event,
                save_to_prefix_cache=save_to_prefix_cache,
                interrupted_by_client=True,
            )
            self._finalize_batch_slot(sl, model_id, exec_dtype, save_post_cache=False)
            return None

        logits = qwen4.logits(x_last)[:, -1]
        if parser.logprobs is not None:
            target_logits = logits.clone() if do_sample and top_k <= 0 else logits
        if mask_tool_id is not None:
            logits = logits.clone()
            logits[:, mask_tool_id] = float("-inf")
        if grammar_fsm is not None and grammar_fsm.active:
            logits = grammar_fsm.apply_mask(logits)
        if penalize:
            penalty_mask = torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
        next_tok = qwen4.sample_token(
            logits,
            eff_temp,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            [],
            generator,
            do_sample=do_sample,
            presence_penalty=presence_penalty,
            penalty_mask=penalty_mask,
        )
        token_id = int(next_tok.reshape(-1)[0].item())
        if penalty_mask is not None:
            penalty_mask.index_fill_(0, next_tok.reshape(-1), True)
        if grammar_fsm is not None:
            grammar_fsm.on_token(token_id)
        t_first = time.perf_counter()
        if parser.logprobs is not None:
            if token_id not in self._decode_skip_ids:
                parser.logprobs.record(target_logits, token_id)
            del target_logits
        del next_tok, logits, x_last

        interrupted_by_stop = False
        if on_event is not None or stop_seqs:
            decoded = (assistant_prefill + self._decode_ids([token_id])).rstrip("\ufffd")
            evs = parser.feed(decoded, final=False)
            if on_event is not None:
                for kind, payload in evs:
                    on_event(kind, payload)
            if parser.stopped:
                interrupted_by_stop = True

        in_thinking = bool(started_in_thinking and self._close_think_token_id is not None)
        thinking_tokens_seen = 0
        if in_thinking:
            if token_id == self._close_think_token_id:
                in_thinking = False
            else:
                thinking_tokens_seen = 1

        sl = _ActiveBatchSlot(
            req=req,
            slot_idx=slot_idx,
            t0=t0,
            t_first=t_first,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            root_prefix_len=root_prefix_len,
            prompt_keys=prompt_keys,
            kv_pos=prompt_tokens,
            next_pos=next_pos,
            max_tokens=max_tokens,
            last_token_id=token_id,
            generated_token_ids=[token_id],
            committed_token_ids=[],
            do_sample=do_sample,
            eff_temp=eff_temp,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            penalize=penalize,
            penalty_mask=penalty_mask,
            generator=generator,
            mask_tool_id=mask_tool_id,
            grammar_fsm=grammar_fsm,
            parser=parser,
            stop_seqs=stop_seqs,
            started_in_thinking=started_in_thinking,
            parse_thinking=parse_thinking,
            parse_tools=parse_tools,
            param_schemas=param_schemas,
            disallow_tool_call=disallow_tool_call,
            assistant_prefill=assistant_prefill,
            on_event=on_event,
            cancel_event=cancel_event,
            save_to_prefix_cache=save_to_prefix_cache,
            interrupted_by_stop=interrupted_by_stop,
            thinking_max_tokens=think_cap,
            in_thinking=in_thinking,
            thinking_tokens_seen=thinking_tokens_seen,
        )

        if token_id in self._stop_token_ids or interrupted_by_stop or max_tokens <= 1:
            self._finalize_batch_slot(sl, model_id, exec_dtype, save_post_cache=False)
            return None

        self._copy_b1_to_batch_slot(cache1, slot_idx, prompt_tokens, batched_kv_model=batched_kv_model)
        self.batched_requests_total += 1
        return sl

    def _run_continuous_batch_loop(self, target_model_id: str) -> None:
        """Continuous B=2..16 lockstep decode loop with dynamic admission, compaction, and sparse QSA."""
        self._wait_for_comfy_idle_sync()
        model_id = self.ensure_model_loaded(target_model_id)
        qwen4 = self._transformer
        device, exec_dtype = self._active_device_and_dtype()
        if not self._ensure_batched_pool(device, exec_dtype):
            # Fall back to single-stream for currently queued requests
            req = None
            with self._sched_lock:
                if self._pending:
                    req = self._pending.popleft()
            if req is not None:
                try:
                    res_pair = self.run_generation_sync(requested_model=req.requested_model, **req.kwargs)
                    if not req.future.done():
                        req.future.set_result(res_pair)
                except Exception as exc:
                    if not req.future.done():
                        req.future.set_exception(exc)
            return

        if hasattr(qwen4, "persist_cuda_graphs"):
            qwen4.persist_cuda_graphs = True
        if hasattr(qwen4.model, "persist_cuda_graphs"):
            qwen4.model.persist_cuda_graphs = True

        cfg = qwen4.model.config
        eff_kv_cap = self._effective_batch_kv_cap
        has_qsa_indexer = (
            cfg.indexer_n_heads > 0
            and cfg.indexer_head_dim > 0
            and cfg.indexer_compress_ratio > 1
            and cfg.indexer_budget >= cfg.indexer_compress_ratio
        )
        indexer_dense_limit = int(cfg.indexer_budget) if has_qsa_indexer else eff_kv_cap
        slots: list[Optional[_ActiveBatchSlot]] = [None] * self._effective_max_batch
        batched_kv_model = self._batched_kv_model
        fatal_exc: Optional[BaseException] = None

        with (
            torch.inference_mode(),
            comfy.model_management.cuda_device_context(device),
            comfy.ops.use_quantized_matmul(self._clip.cond_stage_model, device),
        ):
            try:
                while True:
                    # Cooperatively yield between steps if a ComfyUI /prompt workflow starts
                    if self._is_comfy_prompt_running():
                        ev_before = self._eviction_count
                        self._wait_for_comfy_idle_sync(sync_device=device)
                        if self._eviction_count != ev_before:
                            self.ensure_model_loaded(model_id)
                            if hasattr(qwen4, "persist_cuda_graphs"):
                                qwen4.persist_cuda_graphs = True
                            if hasattr(qwen4.model, "persist_cuda_graphs"):
                                qwen4.model.persist_cuda_graphs = True

                    # 1. Admit newly arrived same-model requests into free slots (stop admitting if pool was evicted)
                    while not self._deferred_single and self._batched_kv_model is batched_kv_model:
                        free_idx = next((i for i, sl in enumerate(slots) if sl is None), None)
                        if free_idx is None:
                            break
                        req: Optional[_BatchRequest] = None
                        with self._sched_lock:
                            if not self._pending:
                                break
                            if self._pending[0].resolved_model_id != model_id:
                                break
                            req = self._pending.popleft()
                        if req.kwargs.get("constrained_spans") is not None:
                            self._deferred_single.append(req)
                            break
                        try:
                            sl = self._prefill_into_batch_slot(
                                req, free_idx, model_id, device, exec_dtype, batched_kv_model
                            )
                            if sl is not None:
                                slots[free_idx] = sl
                        except Exception as exc:
                            if not req.future.done():
                                req.future.set_exception(exc)

                    active_indices = [i for i, sl in enumerate(slots) if sl is not None]
                    self.active_batch_slots = len(active_indices)
                    if not active_indices:
                        break

                    # 2. Compact sparse active slots down when doing so shrinks the bucket
                    n_active = len(active_indices)
                    max_occ = active_indices[-1] + 1
                    if self._pick_batch_bucket(n_active) < self._pick_batch_bucket(max_occ):
                        for src in reversed(active_indices):
                            dst = next((j for j in range(src) if slots[j] is None), None)
                            if dst is None:
                                break
                            sl_mv = slots[src]
                            assert sl_mv is not None
                            self._move_batch_slot(src, dst, sl_mv.kv_pos, batched_kv_model=batched_kv_model)
                            sl_mv.slot_idx = dst
                            slots[dst] = sl_mv
                            slots[src] = None
                        active_indices = [i for i, sl in enumerate(slots) if sl is not None]
                        max_occ = active_indices[-1] + 1

                    # 3. Pick bucket B & build batched step metadata
                    bucket_b = self._pick_batch_bucket(max_occ)
                    host_toks = [0] * bucket_b
                    kv_pos_list = [0] * bucket_b
                    kv_seq_list = [1] * bucket_b
                    rope_pos_list = [0] * bucket_b
                    active_mask = [False] * bucket_b
                    use_sparse = False
                    all_greedy = True
                    any_mask_tool = False

                    for i in active_indices:
                        sl = slots[i]
                        assert sl is not None
                        if n_active > sl.batch_size_peak:
                            sl.batch_size_peak = n_active
                        host_toks[i] = sl.last_token_id
                        kv_pos_list[i] = sl.kv_pos
                        kv_seq_list[i] = sl.kv_pos + 1
                        rope_pos_list[i] = sl.next_pos
                        active_mask[i] = True
                        if sl.kv_pos + 1 > indexer_dense_limit:
                            use_sparse = True
                        g_act = sl.grammar_fsm is not None and sl.grammar_fsm.active
                        if sl.mask_tool_id is not None:
                            any_mask_tool = True
                        if sl.do_sample or sl.penalize or g_act:
                            all_greedy = False

                    # 4. Run ONE batched Whole-Model CUDA Graph (or eager CPU/sparse QSA) step!
                    logits_b, next_tok_b = qwen4.model._run_batched_decode_step(
                        bucket_b,
                        host_toks,
                        kv_pos_list,
                        kv_seq_list,
                        rope_pos_list,
                        active_mask,
                        batched_kv_model,
                        exec_dtype,
                        eff_kv_cap,
                        self._counters,
                        use_sparse=use_sparse,
                    )
                    self.batched_steps_total += 1
                    self.batched_tokens_total += n_active

                    greedy_ids: Optional[list[int]] = None
                    if all_greedy:
                        if not any_mask_tool:
                            greedy_ids = next_tok_b[:max_occ, 0].tolist()
                        else:
                            masked_logits = logits_b[:max_occ].clone()
                            for i in active_indices:
                                sl_m = slots[i]
                                if sl_m is not None and sl_m.mask_tool_id is not None:
                                    masked_logits[i, sl_m.mask_tool_id] = float("-inf")
                            greedy_ids = torch.argmax(masked_logits, dim=-1).tolist()

                    # 5. Sample, stream, and finalize completed slots
                    for i in active_indices:
                        sl = slots[i]
                        assert sl is not None
                        try:
                            sl.committed_token_ids.append(sl.last_token_id)
                            sl.kv_pos += 1
                            sl.next_pos += 1

                            force_close_think = bool(
                                sl.thinking_max_tokens is not None
                                and sl.in_thinking
                                and sl.thinking_tokens_seen >= sl.thinking_max_tokens
                                and self._close_think_token_id is not None
                            )
                            g_act = sl.grammar_fsm is not None and sl.grammar_fsm.active
                            if force_close_think and self._close_think_token_id is not None:
                                tok_id = int(self._close_think_token_id)
                                sl.in_thinking = False
                                sl.thinking_cap_hit = True
                                if sl.penalty_mask is not None:
                                    sl.penalty_mask[tok_id] = True
                            elif all_greedy and greedy_ids is not None:
                                tok_id = int(greedy_ids[i])
                            elif (
                                (not sl.do_sample)
                                and (not sl.penalize)
                                and (sl.mask_tool_id is None)
                                and (not g_act)
                            ):
                                tok_id = int(next_tok_b[i, 0].item())
                            else:
                                row_logits = logits_b[i : i + 1].clone()
                                if sl.mask_tool_id is not None:
                                    row_logits[:, sl.mask_tool_id] = float("-inf")
                                if g_act and sl.grammar_fsm is not None:
                                    row_logits = sl.grammar_fsm.apply_mask(row_logits)
                                nt = qwen4.sample_token(
                                    row_logits,
                                    sl.eff_temp,
                                    sl.top_k,
                                    sl.top_p,
                                    sl.min_p,
                                    sl.repetition_penalty,
                                    [],
                                    sl.generator,
                                    do_sample=sl.do_sample,
                                    presence_penalty=sl.presence_penalty,
                                    penalty_mask=sl.penalty_mask,
                                )
                                if sl.penalty_mask is not None:
                                    sl.penalty_mask.index_fill_(0, nt.reshape(-1), True)
                                tok_id = int(nt.reshape(-1)[0].item())

                            if sl.parser.logprobs is not None and tok_id not in self._decode_skip_ids:
                                sl.parser.logprobs.record(logits_b[i], tok_id)
                            if sl.in_thinking:
                                if tok_id == self._close_think_token_id:
                                    sl.in_thinking = False
                                else:
                                    sl.thinking_tokens_seen += 1
                            if sl.grammar_fsm is not None:
                                sl.grammar_fsm.on_token(tok_id)
                            sl.last_token_id = tok_id
                            sl.generated_token_ids.append(tok_id)

                            if sl.on_event is not None or sl.stop_seqs:
                                decoded = (sl.assistant_prefill + self._decode_ids(sl.generated_token_ids)).rstrip(
                                    "\ufffd"
                                )
                                evs = sl.parser.feed(decoded, final=False)
                                if sl.on_event is not None:
                                    for kind, payload in evs:
                                        sl.on_event(kind, payload)
                                if sl.parser.stopped:
                                    sl.interrupted_by_stop = True

                            cancelled = sl.cancel_event is not None and sl.cancel_event.is_set()
                            if cancelled:
                                sl.interrupted_by_client = True

                            done = (
                                cancelled
                                or sl.interrupted_by_stop
                                or tok_id in self._stop_token_ids
                                or len(sl.generated_token_ids) >= sl.max_tokens
                                or sl.kv_pos >= eff_kv_cap - 1
                            )
                            if done:
                                self._finalize_batch_slot(
                                    sl,
                                    model_id,
                                    exec_dtype,
                                    save_post_cache=not cancelled,
                                    batched_kv_model=batched_kv_model,
                                )
                                slots[i] = None
                        except Exception as slot_exc:
                            if not sl.req.future.done():
                                sl.req.future.set_exception(slot_exc)
                            slots[i] = None
            except BaseException as exc:
                fatal_exc = exc
                raise
            finally:
                err_to_set = fatal_exc or RuntimeError("Batched decode loop terminated unexpectedly.")
                for i, sl in enumerate(slots):
                    if sl is not None:
                        if not sl.req.future.done():
                            sl.req.future.set_exception(err_to_set)
                        slots[i] = None
                self.active_batch_slots = 0
                comfy.model_prefetch.cleanup_prefetch_queues()

    def _scheduler_loop(self) -> None:
        """GPU scheduler thread: B=1 MTP/slab/whole-graph for solo traffic, B=2..16 continuous batching for bursts."""
        while True:
            if self._deferred_single:
                dreq = self._deferred_single.popleft()
                try:
                    self._wait_for_comfy_idle_sync()
                    res_pair = self.run_generation_sync(requested_model=dreq.requested_model, **dreq.kwargs)
                    if not dreq.future.done():
                        dreq.future.set_result(res_pair)
                except Exception as exc:
                    if not dreq.future.done():
                        dreq.future.set_exception(exc)
                continue

            solo_req: Optional[_BatchRequest] = None
            batch_model_id: Optional[str] = None
            with self._sched_cond:
                while not self._pending and not self._sched_stop:
                    self._sched_cond.wait(timeout=0.5)
                if self._sched_stop and not self._pending:
                    return
                if (
                    self.max_batch_size > 1
                    and len(self._pending) == 1
                    and self.batch_coalesce_ms > 0.0
                ):
                    self._sched_cond.wait(timeout=self.batch_coalesce_ms / 1000.0)
                if (
                    self.max_batch_size > 1
                    and len(self._pending) >= 2
                    and self._pending[0].resolved_model_id == self._pending[1].resolved_model_id
                ):
                    batch_model_id = self._pending[0].resolved_model_id
                elif self._pending:
                    solo_req = self._pending.popleft()

            if batch_model_id is not None:
                try:
                    self._run_continuous_batch_loop(batch_model_id)
                except Exception as exc:
                    logger.exception("OpenAI API batched scheduler error: %s", exc)
                    with self._sched_lock:
                        while self._pending and self._pending[0].resolved_model_id == batch_model_id:
                            failed_req = self._pending.popleft()
                            if not failed_req.future.done():
                                failed_req.future.set_exception(exc)
            elif solo_req is not None:
                try:
                    self._wait_for_comfy_idle_sync()
                    res_pair = self.run_generation_sync(requested_model=solo_req.requested_model, **solo_req.kwargs)
                    if not solo_req.future.done():
                        solo_req.future.set_result(res_pair)
                except Exception as exc:
                    if not solo_req.future.done():
                        solo_req.future.set_exception(exc)

    def _decode_ids(self, token_ids: list[int]) -> str:
        if not token_ids:
            return ""
        if self._decode_skip_ids:
            skip = self._decode_skip_ids
            token_ids = [t for t in token_ids if t not in skip]
            if not token_ids:
                return ""
        if self._hf_tokenizer is not None:
            return self._hf_tokenizer.decode(token_ids, skip_special_tokens=False)
        return self._clip.decode(token_ids, skip_special_tokens=False)

    def _mask_span(self, spans, logits):
        vocab = self._get_grammar_vocab()
        if self._case_groups is None:
            self._case_groups = {}
            self._max_piece = 0
            for tid, piece in vocab.id_to_piece.items():
                self._case_groups.setdefault(piece.lower(), []).append(tid)
                self._max_piece = max(self._max_piece, len(piece))
        return spans.mask(logits, vocab.id_to_piece, self._case_groups, self._max_piece)

    def _get_grammar_vocab(self) -> Optional[GrammarVocabIndex]:
        if self._grammar_vocab is None and self._hf_tokenizer is not None:
            self._grammar_vocab = GrammarVocabIndex.from_hf_tokenizer(
                self._hf_tokenizer, self._close_tool_call_token_id
            )
        return self._grammar_vocab

    @staticmethod
    def _slice_pos_ids(pos: Optional[torch.Tensor], start: int, end: int) -> Optional[torch.Tensor]:
        if pos is None:
            return None
        if pos.ndim == 3:
            return pos[:, :, start:end]
        return pos[:, start:end]

    def _encode_image_cached(
        self,
        loaded_img: LoadedImage,
        device: torch.device,
        exec_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self.vision_cache.get(loaded_img.sha256)
        if cached is not None:
            self.vision_cache.move_to_end(loaded_img.sha256)
            if cached[0].device == device and cached[0].dtype == exec_dtype:
                return cached
            return (cached[0].to(device, dtype=exec_dtype), cached[1].to(device))
        vis_emb, grid = self._transformer.preprocess_embed(
            {"type": "image", "data": loaded_img.tensor, "original_type": "image"},
            device,
        )
        offload_cpu = bool(getattr(comfy.memory_management, "aimdo_enabled", False))
        pair = (vis_emb.detach().to(device, dtype=exec_dtype), grid.detach().to(device))
        del vis_emb, grid
        if offload_cpu and device.type == "cuda":
            stored = (pair[0].to(device="cpu", copy=True), pair[1].to(device="cpu", copy=True))
            # Release transient FP32 ViT workspace segments back to the CUDA driver so
            # DynamicVRAM (aimdo) never starves across consecutive variable-size vision calls.
            torch.cuda.empty_cache()
        else:
            stored = pair
        self.vision_cache[loaded_img.sha256] = stored
        while len(self.vision_cache) > VISION_CACHE_SLOTS:
            self.vision_cache.popitem(last=False)
        return pair

    def _prepare_qwen4_inputs(
        self,
        prompt_text: str,
        images: list[LoadedImage],
        device: torch.device,
        exec_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], tuple[Any, ...], list[dict[str, Any]]]:
        raw_tensors = [im.tensor for im in images]
        if images or prompt_text.startswith("<|im_start|>"):
            tok_dict = self._clip.tokenize(prompt_text, images=raw_tensors, min_length=1)
        else:
            tok_dict = self._clip.tokenize(prompt_text, skip_template=True, min_length=1)

        tokens = next(iter(tok_dict.values())) if isinstance(tok_dict, dict) else tok_dict
        seq_items = [t[0] for t in tokens[0]]

        embed_parts: list[torch.Tensor] = []
        embeds_info: list[dict[str, Any]] = []
        prefix_keys: list[Any] = []
        ple_ids: list[int] = []
        cfg = self._transformer.model.config
        need_ple = cfg.ple_layer_idx >= 0
        ple_img_id = cfg.ple_image_token_id if cfg.ple_image_token_id is not None else cfg.ple_eos_token_id

        text_run: list[int] = []
        img_cursor = 0
        cur_len = 0

        def flush_text_run() -> None:
            nonlocal text_run, cur_len
            if not text_run:
                return
            ids_t = torch.tensor([text_run], dtype=torch.long, device=device)
            embed = self._transformer.model.embed_tokens
            if (
                hasattr(embed, "_v")
                and getattr(embed, "weight_lowvram_function", None) is None
                and len(getattr(embed, "weight_function", ())) == 0
                and callable(getattr(embed, "host_rows", None))
                and (
                    comfy.ops.vbar_above_watermark(embed)
                    or getattr(comfy.memory_management, "aimdo_enabled", False)
                )
            ):
                emb = embed.host_rows(ids_t, out_dtype=exec_dtype)
            else:
                try:
                    emb = embed(ids_t, out_dtype=exec_dtype)
                except TypeError:
                    emb = embed(ids_t).to(exec_dtype)
            embed_parts.append(emb)
            prefix_keys.extend(text_run)
            if need_ple:
                ple_ids.extend(text_run)
            cur_len += len(text_run)
            text_run = []

        for item in seq_items:
            if isinstance(item, int):
                text_run.append(item)
            elif isinstance(item, dict) and item.get("type") == "image":
                flush_text_run()
                loaded = images[img_cursor]
                img_cursor += 1
                vis_emb, grid = self._encode_image_cached(loaded, device, exec_dtype)
                if vis_emb.ndim == 2:
                    vis_emb = vis_emb.unsqueeze(0)
                n_vis = int(vis_emb.shape[1])
                embeds_info.append(
                    {
                        "type": "image",
                        "index": cur_len,
                        "size": n_vis,
                        "extra": grid,
                    }
                )
                embed_parts.append(vis_emb)
                prefix_keys.extend(("img", loaded.sha256, idx) for idx in range(n_vis))
                if need_ple:
                    ple_ids.extend([int(ple_img_id)] * n_vis)
                cur_len += n_vis
            else:
                raise OpenAIAPIError(400, f"Unsupported multimodal token item: {type(item).__name__}")
        flush_text_run()

        if not embed_parts:
            raise OpenAIAPIError(400, "Prompt tokenized to zero tokens.")

        embeds = torch.cat(embed_parts, dim=1) if len(embed_parts) > 1 else embed_parts[0]
        position_ids = qwen_vl.qwen2vl_mrope_position_ids(embeds_info, cur_len, device)
        if position_ids is None:
            position_ids = torch.arange(cur_len, device=device, dtype=torch.long).unsqueeze(0)
        expanded_ids = torch.tensor([ple_ids], dtype=torch.long, device=device) if need_ple else None
        return embeds, position_ids, expanded_ids, tuple(prefix_keys), embeds_info

    def _run_qwen4_sync(
        self,
        *,
        prompt_text: str,
        images: list[LoadedImage],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        seed: int,
        stop_seqs: list[str],
        started_in_thinking: bool,
        parse_thinking: bool,
        parse_tools: bool,
        param_schemas: dict[str, dict[str, str]],
        disallow_tool_call: bool = False,
        assistant_prefill: str = "",
        on_event: Optional[Callable[[str, Any], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        save_to_prefix_cache: bool = True,
        root_prefix_text: str = "",
        tool_call_grammar: bool = False,
        mtp_opt: Any = None,
        thinking_max_tokens: Optional[int] = None,
        trace_ctx: Optional[HotTraceContext] = None,
        top_logprobs: Optional[int] = None,
        constrained_spans: Optional[_ConstrainedSpans] = None,
    ) -> dict[str, Any]:
        if self._counters is not None:
            self._counters.reset()
        comfy.model_management.interrupt_current_processing(False)

        t0 = time.perf_counter()
        qwen4 = self._transformer
        device, exec_dtype = self._active_device_and_dtype()
        if trace_ctx is None:
            trace_ctx = HotTraceContext(enabled=False, device=device)
        else:
            trace_ctx.bind_device(device)

        # Auto-load sibling or configured native mtp.* sidecar if available
        self._maybe_load_mtp_sidecar(device, exec_dtype)

        # Keep captured graphs alive across consecutive OpenAI turns; free_memory() hook resets immediately on pressure.
        if hasattr(qwen4, "persist_cuda_graphs"):
            qwen4.persist_cuda_graphs = True
        if hasattr(qwen4.model, "persist_cuda_graphs"):
            qwen4.model.persist_cuda_graphs = True
        if (
            device.type == "cuda"
            and hasattr(qwen4.model, "graph_block_group_size")
            and int(getattr(qwen4.model, "graph_block_group_size", 1)) == 1
        ):
            qwen4.model.graph_block_group_size = 4

        c_pre = self._counters.as_dict() if self._counters is not None else {}

        if device.type == "cuda" and getattr(comfy.memory_management, "aimdo_enabled", False):
            idle_reserved = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            if torch.cuda.mem_get_info(device)[0] < (512 << 20) or idle_reserved > (256 << 20):
                torch.cuda.empty_cache()

        with (
            trace_ctx.range("openai.request"),
            torch.inference_mode(),
            comfy.model_management.cuda_device_context(device),
            comfy.ops.use_quantized_matmul(self._clip.cond_stage_model, device),
            contextlib.ExitStack() as req_stack,
        ):
            embeds, position_ids, initial_input_ids, prompt_keys, embeds_info = self._prepare_qwen4_inputs(
                prompt_text, images, device, exec_dtype
            )
            prompt_tokens = int(embeds.shape[1])
            if prompt_tokens >= self.max_seq_len:
                raise OpenAIAPIError(
                    400,
                    f"Prompt length ({prompt_tokens} tokens) exceeds max sequence capacity ({self.max_seq_len}).",
                )
            eff_max_tokens = min(int(max_tokens), max(1, self.max_seq_len - prompt_tokens))

            cfg = qwen4.model.config
            kv_mode = str(getattr(cfg, "kv_cache_mode", "bf16"))
            sink_len = int(getattr(cfg, "kv_sink_len", 0)) if kv_mode == "int8_sink5" else 0
            min_graph_past = max(1, sink_len)
            max_cache_len = min(self.max_seq_len, max(prompt_tokens + eff_max_tokens + 64, 512))
            if device.type == "cuda":
                cache = qwen4.model._borrow_resident_kv_cache(
                    1, self.max_seq_len, device, exec_dtype, kv_mode=kv_mode
                )
            else:
                cache = qwen4.init_kv_cache(1, max_cache_len, device, exec_dtype)
                if isinstance(cache, KVCacheModel):
                    with torch.inference_mode(False), torch.no_grad():
                        cache.to_empty(device=device)
                        for p in cache.parameters():
                            p.zero_()
                        for c_item in cache.caches + cache.extra_caches:
                            storage = getattr(c_item, "storage", None)
                            if storage is not None and hasattr(c_item, "state_tensors"):
                                for s_key, (owner, attr_name) in c_item.state_tensors().items():
                                    if s_key in storage and hasattr(storage[s_key], "weight"):
                                        setattr(owner, attr_name, storage[s_key].weight.data)
                                c_item.storage = None
            past_key_values = cache.caches
            ple_state = cache.extra_caches[0] if (cfg.ple_layer_idx >= 0 and cache.extra_caches) else None

            # Native Qwen4MTPHead request resolution & KV cache (works on both whole-graph and DynamicVRAM CLOCK slab)
            draft_k, mtp_adaptive, mtp_mode_label = self._resolve_mtp_request(mtp_opt)
            mtp_capable = (
                draft_k > 0
                and getattr(qwen4, "mtp", None) is not None
                and device.type == "cuda"
                and exec_dtype == torch.bfloat16
                and hasattr(qwen4, "_borrow_mtp_kv_cache")
                and (
                    hasattr(qwen4.model, "_run_whole_verify_graph_step")
                    or hasattr(qwen4.model, "_run_eager_verify_step")
                )
            )
            mtp_kv = qwen4._borrow_mtp_kv_cache(self.max_seq_len, device, exec_dtype) if mtp_capable else None
            mtp_aligned = bool(mtp_capable and mtp_kv is not None)

            dynamic_vram = bool(
                getattr(comfy.memory_management, "aimdo_enabled", False)
                and not comfy.model_management.is_device_cpu(device)
            )
            slab_banks = (
                qwen4._slab_banks()
                if (dynamic_vram and callable(getattr(qwen4, "_slab_banks", None)))
                else []
            )
            if slab_banks and callable(getattr(qwen4, "_reserve_slab_weights", None)):
                req_stack.enter_context(qwen4._reserve_slab_weights(slab_banks, device))

            # Prefix cache lookup (session + pinned root pools)
            snap = self.prefix_cache.lookup(prompt_keys) if self.prefix_cache.max_slots > 0 else None
            cached_tokens = 0
            restored_last_hc = None
            if snap is not None and snap.seq_len < prompt_tokens:
                with trace_ctx.range("openai.prefix_restore"):
                    cached_tokens, restored_last_hc = self.prefix_cache.restore_into(
                        snap, cache, mtp_kv=mtp_kv if mtp_aligned else None
                    )
                if mtp_aligned and restored_last_hc is None:
                    mtp_aligned = False

            rep_pen = validate_repetition_penalty(repetition_penalty)
            penalize = penalty_active(rep_pen, presence_penalty)
            do_sample = temperature > 1e-6
            is_greedy = not do_sample
            eff_temp = max(temperature, 1e-5)
            generator = None
            if do_sample:
                generator = torch.Generator(device=device)
                generator.manual_seed(int(seed))

            mask_tool_id = self._tool_call_token_id if disallow_tool_call else None
            grammar_fsm: Optional[ToolCallGrammarFSM] = None
            if tool_call_grammar and parse_tools and not disallow_tool_call and param_schemas:
                gvocab = self._get_grammar_vocab()
                if gvocab is not None:
                    grammar_fsm = ToolCallGrammarFSM(
                        gvocab,
                        param_schemas,
                        self._tool_call_token_id,
                        self._close_tool_call_token_id,
                        assistant_prefill=assistant_prefill,
                    )

            # Standalone pinned [system + # Tools] root-prefix boundary
            root_prefix_len = 0
            if (
                save_to_prefix_cache
                and self.prefix_cache.max_slots > 0
                and root_prefix_text
                and prompt_text.startswith(root_prefix_text)
            ):
                r_tok_dict = self._clip.tokenize(root_prefix_text, skip_template=True, min_length=1)
                r_tokens = next(iter(r_tok_dict.values())) if isinstance(r_tok_dict, dict) else r_tok_dict
                root_ids = tuple(int(t[0]) for t in r_tokens[0] if isinstance(t[0], int))
                if 8 <= len(root_ids) < prompt_tokens and prompt_keys[: len(root_ids)] == root_ids:
                    root_prefix_len = len(root_ids)
            need_root_snap = root_prefix_len > cached_tokens and root_prefix_len < prompt_tokens

            parser = IncrementalStreamParser(
                started_in_thinking=started_in_thinking,
                parse_thinking=parse_thinking,
                parse_tools=parse_tools,
                param_schemas=param_schemas,
                stop_seqs=stop_seqs,
            )

            spans = constrained_spans
            if spans is not None and self._hf_tokenizer is None:
                raise OpenAIAPIError(400, "Constrained spans require a tokenizer with a vocabulary.")
            if top_logprobs is not None:
                parser.logprobs = _TokenLogprobs(self._hf_tokenizer or self._clip, top_logprobs, assistant_prefill)

            # Chunked prefill of uncached suffix [cached_tokens : prompt_tokens]
            x_last: Optional[torch.Tensor] = None
            prev_res_hc_last = restored_last_hc
            need_hc_prefill = bool(mtp_aligned and mtp_kv is not None)
            c0 = cached_tokens
            chunk_idx = 0
            prefill_cancelled = False
            with trace_ctx.range("openai.prefill"):
                while c0 < prompt_tokens:
                    if cancel_event is not None and cancel_event.is_set():
                        prefill_cancelled = True
                        break
                    c1 = min(prompt_tokens, c0 + PREFILL_CHUNK_SIZE)
                    if need_root_snap and c0 < root_prefix_len < c1:
                        c1 = root_prefix_len
                    chunk_embeds = embeds[:, c0:c1, :]
                    chunk_pos = self._slice_pos_ids(position_ids, c0, c1)
                    chunk_ids = initial_input_ids[:, c0:c1] if initial_input_ids is not None else None
                    with trace_ctx.range(f"openai.prefill_chunk_{chunk_idx}"):
                        if need_hc_prefill:
                            x_chunk, res_hc_chunk, past_key_values = qwen4.prefill(
                                chunk_embeds,
                                past_key_values,
                                position_ids=chunk_pos,
                                input_ids=chunk_ids,
                                ple_state=ple_state,
                                embeds_info=embeds_info if (c0 == 0 and embeds_info) else None,
                                return_hc_hidden=True,
                            )
                        else:
                            x_chunk, res_hc_chunk, past_key_values = qwen4.prefill(
                                chunk_embeds,
                                past_key_values,
                                position_ids=chunk_pos,
                                input_ids=chunk_ids,
                                ple_state=ple_state,
                                embeds_info=embeds_info if (c0 == 0 and embeds_info) else None,
                            )
                    x_last = x_chunk[:, -1:, :]
                    if mtp_aligned and mtp_kv is not None and res_hc_chunk is not None:
                        if c0 == 0:
                            if c1 > 1:
                                mtp_pos = self._slice_pos_ids(position_ids, 1, c1)
                                mtp_freqs = qwen4.model.compute_freqs_cis(mtp_pos, device)
                                qwen4.mtp(
                                    embeds[:, 1:c1, :],
                                    res_hc_chunk[:, :-1, :, :],
                                    mtp_freqs,
                                    past_key_value=mtp_kv,
                                    position_ids=mtp_pos,
                                )
                        else:
                            assert prev_res_hc_last is not None
                            if c1 - c0 == 1:
                                mtp_hc_in = prev_res_hc_last
                            else:
                                mtp_hc_in = torch.cat([prev_res_hc_last, res_hc_chunk[:, :-1, :, :]], dim=1)
                            mtp_pos = self._slice_pos_ids(position_ids, c0, c1)
                            mtp_freqs = qwen4.model.compute_freqs_cis(mtp_pos, device)
                            qwen4.mtp(
                                embeds[:, c0:c1, :],
                                mtp_hc_in,
                                mtp_freqs,
                                past_key_value=mtp_kv,
                                position_ids=mtp_pos,
                            )
                        prev_res_hc_last = res_hc_chunk[:, -1:, :, :].contiguous()
                    c0 = c1
                    chunk_idx += 1
                    if need_root_snap and c0 == root_prefix_len:
                        self.prefix_cache.save(
                            prompt_keys[:root_prefix_len],
                            cache,
                            is_root=True,
                            mtp_kv=mtp_kv if mtp_aligned else None,
                            last_res_hc=prev_res_hc_last if mtp_aligned else None,
                        )
                        need_root_snap = False

            if prefill_cancelled or c0 != prompt_tokens:
                x_last = None

            # Snapshot A: Post-prefill state (only when full prompt prefill completed cleanly)
            if save_to_prefix_cache and self.prefix_cache.max_slots > 0 and prompt_tokens >= 8 and x_last is not None:
                self.prefix_cache.save(
                    prompt_keys,
                    cache,
                    mtp_kv=mtp_kv if mtp_aligned else None,
                    last_res_hc=prev_res_hc_last if mtp_aligned else None,
                )

            anchor_hc: Optional[torch.Tensor] = prev_res_hc_last if mtp_aligned else None
            next_pos = int(position_ids[..., -1].max()) + 1
            del embeds, position_ids

            generated_token_ids: list[int] = []
            committed_token_ids: list[int] = []
            t_first: Optional[float] = None
            interrupted_by_stop = False
            interrupted_by_client = False
            slab_graph_used = False
            mtp_steps = 0
            mtp_draft_total = 0
            mtp_draft_accepted = 0
            mtp_emitted_total = 0
            mtp_rollbacks = 0
            mtp_paused_adaptive = False

            think_cap = (
                int(thinking_max_tokens)
                if (thinking_max_tokens is not None and int(thinking_max_tokens) > 0)
                else None
            )
            in_thinking = bool(started_in_thinking and self._close_think_token_id is not None)
            thinking_tokens_seen = 0
            thinking_cap_hit = False

            def _track_think(tid: int) -> None:
                nonlocal in_thinking, thinking_tokens_seen
                if in_thinking:
                    if tid == self._close_think_token_id:
                        in_thinking = False
                    else:
                        thinking_tokens_seen += 1

            if x_last is None:
                interrupted_by_client = True
            else:
                with trace_ctx.range("openai.first_token"):
                    logits = qwen4.logits(x_last)[:, -1]
                    if parser.logprobs is not None:
                        target_logits = logits.clone() if do_sample and top_k <= 0 else logits
                    if mask_tool_id is not None:
                        logits = logits.clone()
                        logits[:, mask_tool_id] = float("-inf")
                    if grammar_fsm is not None and grammar_fsm.active:
                        logits = grammar_fsm.apply_mask(logits)
                    penalty_mask = (
                        torch.zeros((logits.shape[-1],), dtype=torch.bool, device=device)
                        if penalize
                        else None
                    )
                    next_tok = qwen4.sample_token(
                        logits,
                        eff_temp,
                        top_k,
                        top_p,
                        min_p,
                        rep_pen,
                        [],
                        generator,
                        do_sample=do_sample,
                        presence_penalty=presence_penalty,
                        penalty_mask=penalty_mask,
                    )
                    decode_tokens = torch.empty((1, 1), dtype=torch.long, device=device)
                    decode_tokens.copy_(next_tok)
                    if penalty_mask is not None:
                        penalty_mask.index_fill_(0, decode_tokens[0], True)
                    token_id = int(decode_tokens[0].item())
                    _track_think(token_id)
                    if grammar_fsm is not None:
                        grammar_fsm.on_token(token_id)
                    t_first = time.perf_counter()
                    if parser.logprobs is not None:
                        if token_id not in self._decode_skip_ids:
                            parser.logprobs.record(target_logits, token_id)
                        del target_logits
                    if spans is not None:
                        spans.advance(self._decode_ids([token_id]))
                    del next_tok, logits, x_last

                generated_token_ids.append(token_id)
                last_host_token_id = token_id

                if on_event is not None or stop_seqs:
                    decoded = (assistant_prefill + self._decode_ids(generated_token_ids)).rstrip("\ufffd")
                    evs = parser.feed(decoded, final=False)
                    if on_event is not None:
                        for kind, payload in evs:
                            on_event(kind, payload)
                    if parser.stopped:
                        interrupted_by_stop = True

                has_qsa_indexer = (
                    cfg.indexer_n_heads > 0
                    and cfg.indexer_head_dim > 0
                    and cfg.indexer_compress_ratio > 1
                    and cfg.indexer_budget >= cfg.indexer_compress_ratio
                )
                indexer_dense_limit = int(cfg.indexer_budget) if has_qsa_indexer else self.max_seq_len

                whole_graph_stack: Optional[contextlib.ExitStack] = None
                whole_graph_sig: Optional[tuple[Any, ...]] = None
                slab_graph_sig: Optional[tuple[Any, ...]] = None
                mtp_graph_sig: Optional[tuple[Any, ...]] = None
                whole_graph_kv_cap = self.max_seq_len
                pending_graph_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None
                pending_committed_tok: Optional[int] = None

                def _exit_whole_graph_stack() -> None:
                    nonlocal whole_graph_stack, whole_graph_sig, slab_graph_sig, mtp_graph_sig
                    nonlocal pending_graph_out, pending_committed_tok
                    if pending_graph_out is not None and device.type == "cuda":
                        torch.cuda.current_stream(device).synchronize()
                        pending_graph_out = None
                        pending_committed_tok = None
                    if whole_graph_stack is not None:
                        whole_graph_stack.close()
                        whole_graph_stack = None
                    whole_graph_sig = None
                    slab_graph_sig = None
                    mtp_graph_sig = None

                def _validate_graph_paths() -> None:
                    nonlocal whole_graph_stack, whole_graph_sig, slab_graph_sig, mtp_graph_sig, whole_graph_kv_cap
                    if whole_graph_stack is not None or comfy.model_management.args.disable_cuda_graphs:
                        return
                    validate_slab_fn = getattr(qwen4.model, "_validate_slab_graph_eligibility", None)
                    run_slab_fn = getattr(qwen4.model, "_run_slab_graph_step", None)
                    can_try_whole = (
                        device.type == "cuda"
                        and exec_dtype == torch.bfloat16
                        and getattr(qwen4.model, "enable_block_cuda_graphs", False)
                        and getattr(qwen4.model, "enable_whole_model_cuda_graph", False)
                    )
                    can_try_slab = callable(validate_slab_fn) and callable(run_slab_fn)
                    if not (can_try_whole or can_try_slab):
                        return
                    stack = contextlib.ExitStack()
                    sig = None
                    s_sig = None
                    try:
                        for kv_item in past_key_values:
                            stack.enter_context(kv_item.cast(device))
                        if ple_state is not None:
                            stack.enter_context(ple_state.cast(device))
                        if can_try_whole:
                            sig = qwen4.model._validate_whole_model_graph_eligibility(
                                device, exec_dtype, past_key_values, ple_state, has_padding_mask=False
                            )
                        if sig is None and can_try_slab:
                            s_sig = validate_slab_fn(
                                device, exec_dtype, past_key_values, ple_state, has_padding_mask=False
                            )
                    except Exception:
                        stack.close()
                        sig = None
                        s_sig = None
                    if sig is not None:
                        whole_graph_stack = stack
                        whole_graph_sig = sig
                        whole_graph_kv_cap = int(sig[4]) if (len(sig) > 4 and int(sig[4]) > 0) else self.max_seq_len
                        if mtp_aligned and mtp_kv is not None:
                            mtp_graph_sig = qwen4._validate_mtp_draft_graph_eligibility(device, exec_dtype, mtp_kv)
                    elif s_sig is not None:
                        whole_graph_stack = stack
                        slab_graph_sig = s_sig
                        if len(s_sig) > 5 and isinstance(s_sig[5], int) and s_sig[5] > 0:
                            whole_graph_kv_cap = int(s_sig[5])
                        elif len(s_sig) > 4 and isinstance(s_sig[4], int) and s_sig[4] > 0:
                            whole_graph_kv_cap = int(s_sig[4])
                        else:
                            whole_graph_kv_cap = self.max_seq_len
                    else:
                        stack.close()

                verify_m = draft_k + 1 if draft_k > 0 else 1
                mtp_breakeven = MTP_BREAKEVEN_TAU.get(draft_k, 2.25)
                mtp_ewma_tau = float(verify_m)
                mtp_active = bool(mtp_aligned and draft_k > 0)
                can_mtp_verify_block = bool(
                    hasattr(qwen4.model, "_run_eager_verify_step")
                    and hasattr(qwen4, "_mtp_tail")
                    and hasattr(qwen4, "_run_mtp_graph")
                )

                if (
                    not interrupted_by_stop
                    and token_id not in self._stop_token_ids
                    and eff_max_tokens > 1
                ):
                    _validate_graph_paths()
                    if mtp_active and not (
                        (whole_graph_sig is not None and mtp_graph_sig is not None)
                        or can_mtp_verify_block
                    ):
                        mtp_active = False

                    max_graph_past = min(whole_graph_kv_cap, indexer_dense_limit)
                    step = 1
                    try:
                        with trace_ctx.hot_decode_window():
                            while len(generated_token_ids) < eff_max_tokens:
                                if cancel_event is not None and cancel_event.is_set():
                                    interrupted_by_client = True
                                    break
                                # Cooperatively yield to an active ComfyUI /prompt workflow between decode steps
                                if self._is_comfy_prompt_running():
                                    _exit_whole_graph_stack()
                                    ev_before = self._eviction_count
                                    self._wait_for_comfy_idle_sync(sync_device=device)
                                    if self._eviction_count != ev_before and self._loaded_model_id:
                                        self.ensure_model_loaded(self._loaded_model_id)
                                        if hasattr(qwen4, "persist_cuda_graphs"):
                                            qwen4.persist_cuda_graphs = True
                                        if hasattr(qwen4.model, "persist_cuda_graphs"):
                                            qwen4.model.persist_cuda_graphs = True
                                    _validate_graph_paths()
                                    max_graph_past = min(whole_graph_kv_cap, indexer_dense_limit)
                                    if mtp_active and not (
                                        (whole_graph_sig is not None and mtp_graph_sig is not None)
                                        or can_mtp_verify_block
                                    ):
                                        mtp_active = False

                                past_len = int(past_key_values[0].index)
                                force_close_think = bool(
                                    think_cap is not None
                                    and in_thinking
                                    and thinking_tokens_seen >= think_cap
                                    and self._close_think_token_id is not None
                                )
                                mtp_ok_for_think_cap = (
                                    think_cap is None
                                    or not in_thinking
                                    or (think_cap - thinking_tokens_seen) > verify_m
                                )
                                grammar_active = grammar_fsm is not None and grammar_fsm.active
                                span_active = spans is not None and spans.active
                                rem_tokens = eff_max_tokens - len(generated_token_ids)

                                with trace_ctx.range(f"openai.decode_step_{step}"):
                                    # Path A: Adaptive Native Qwen4MTPHead Speculative Verify (M=K+1)
                                    # Supports BOTH whole-model CUDA graphs (24 GB) AND DynamicVRAM CLOCK-slab block CUDA graphs (12 GB)
                                    use_whole_verify = bool(
                                        whole_graph_sig is not None
                                        and mtp_graph_sig is not None
                                        and mtp_kv is not None
                                        and (past_len + verify_m) <= max_graph_past
                                        and (int(mtp_kv.index) + draft_k + 1) <= min(int(mtp_graph_sig[3]), indexer_dense_limit)
                                    )
                                    use_block_verify = bool(
                                        not use_whole_verify
                                        and can_mtp_verify_block
                                        and mtp_kv is not None
                                        and (past_len + verify_m) <= self.max_seq_len
                                        and (int(mtp_kv.index) + draft_k + 1) <= int(mtp_kv.capacity)
                                    )
                                    if (
                                        mtp_active
                                        and not span_active
                                        and mtp_ok_for_think_cap
                                        and not grammar_active
                                        and pending_graph_out is None
                                        and mtp_kv is not None
                                        and anchor_hc is not None
                                        and rem_tokens >= 2
                                        and past_len >= min_graph_past
                                        and (use_whole_verify or use_block_verify)
                                    ):
                                        mtp_pos_start = int(mtp_kv.index)
                                        draft_tokens: list[int] = []
                                        draft_q_probs: list[torch.Tensor] = []
                                        cur_d_tok = last_host_token_id
                                        cur_d_hc = anchor_hc
                                        draft_pen_mask = (
                                            penalty_mask.clone() if (penalize and penalty_mask is not None) else None
                                        )
                                        if use_block_verify:
                                            _exit_whole_graph_stack()
                                            if is_greedy and not penalize and mask_tool_id is None:
                                                with qwen4._mtp_tail(cur_d_hc, mtp_kv) as mtp_sig:
                                                    if mtp_sig is not None:
                                                        decode_tokens.fill_(cur_d_tok)
                                                        _, ids, _ = qwen4._run_mtp_graph(
                                                            mtp_sig,
                                                            decode_tokens,
                                                            cur_d_hc,
                                                            next_pos,
                                                            mtp_kv,
                                                            draft_k,
                                                            self._counters,
                                                        )
                                                        draft_tokens = [int(x) for x in ids[1 : verify_m].tolist()]
                                                    else:
                                                        for k_idx in range(draft_k):
                                                            tok_t = torch.tensor([[cur_d_tok]], dtype=torch.long, device=device)
                                                            _, d_argmax, next_hc = qwen4._run_eager_mtp_draft_step(
                                                                tok_t,
                                                                cur_d_hc,
                                                                next_pos + k_idx,
                                                                mtp_kv,
                                                                device,
                                                                exec_dtype,
                                                            )
                                                            cur_d_hc = next_hc
                                                            d_id = int(d_argmax[0, 0].item())
                                                            draft_tokens.append(d_id)
                                                            cur_d_tok = d_id
                                            else:
                                                with qwen4._mtp_tail(cur_d_hc, mtp_kv) as mtp_sig:
                                                    for k_idx in range(draft_k):
                                                        tok_t = torch.tensor([[cur_d_tok]], dtype=torch.long, device=device)
                                                        d_rope_pos = next_pos + k_idx
                                                        if mtp_sig is not None and qwen4.model._screened_head is None:
                                                            d_lg, ids, next_hc = qwen4._run_mtp_graph(
                                                                mtp_sig,
                                                                tok_t,
                                                                cur_d_hc,
                                                                d_rope_pos,
                                                                mtp_kv,
                                                                1,
                                                                self._counters,
                                                            )
                                                            d_argmax = ids[1:].view(1, 1)
                                                        else:
                                                            d_lg, d_argmax, next_hc = qwen4._run_eager_mtp_draft_step(
                                                                tok_t,
                                                                cur_d_hc,
                                                                d_rope_pos,
                                                                mtp_kv,
                                                                device,
                                                                exec_dtype,
                                                            )
                                                        d_lg_1d = d_lg[0]
                                                        cur_d_hc = next_hc.clone() if (k_idx + 1 < draft_k) else next_hc
                                                        if is_greedy:
                                                            lg_adj = d_lg_1d.clone().unsqueeze(0)
                                                            if mask_tool_id is not None:
                                                                lg_adj[:, mask_tool_id] = float("-inf")
                                                            if draft_pen_mask is not None:
                                                                lg_adj = torch.where(
                                                                    draft_pen_mask.unsqueeze(0),
                                                                    apply_penalty(lg_adj, rep_pen, presence_penalty),
                                                                    lg_adj,
                                                                )
                                                            d_id = int(torch.argmax(lg_adj[0], dim=-1).item())
                                                        else:
                                                            lg_in = d_lg_1d
                                                            if mask_tool_id is not None:
                                                                lg_in = d_lg_1d.clone()
                                                                lg_in[mask_tool_id] = float("-inf")
                                                            q_p = qwen4._filtered_full_probs(
                                                                lg_in,
                                                                eff_temp,
                                                                top_k,
                                                                top_p,
                                                                min_p,
                                                                rep_pen,
                                                                presence_penalty,
                                                                draft_pen_mask,
                                                            )
                                                            draft_q_probs.append(q_p)
                                                            d_id = int(
                                                                torch.multinomial(q_p, num_samples=1, generator=generator).item()
                                                            )
                                                        draft_tokens.append(d_id)
                                                        cur_d_tok = d_id
                                                        if draft_pen_mask is not None:
                                                            draft_pen_mask[d_id] = True
                                        else:
                                            for k_idx in range(draft_k):
                                                d_kv_pos = int(mtp_kv.index)
                                                d_rope_pos = next_pos + k_idx
                                                d_lg, d_argmax, next_hc = qwen4._run_mtp_draft_graph_step(
                                                    mtp_graph_sig,
                                                    cur_d_tok,
                                                    cur_d_hc,
                                                    d_kv_pos,
                                                    d_rope_pos,
                                                    mtp_kv,
                                                    exec_dtype,
                                                    self._counters,
                                                )
                                                mtp_kv.advance(1)
                                                d_lg_1d = d_lg[0]
                                                cur_d_hc = next_hc.clone() if (k_idx + 1 < draft_k) else next_hc

                                                if is_greedy and not penalize and mask_tool_id is None:
                                                    d_id = int(d_argmax[0, 0].item())
                                                elif is_greedy:
                                                    lg_adj = d_lg_1d.clone().unsqueeze(0)
                                                    if mask_tool_id is not None:
                                                        lg_adj[:, mask_tool_id] = float("-inf")
                                                    if draft_pen_mask is not None:
                                                        lg_adj = torch.where(
                                                            draft_pen_mask.unsqueeze(0),
                                                            apply_penalty(lg_adj, rep_pen, presence_penalty),
                                                            lg_adj,
                                                        )
                                                    d_id = int(torch.argmax(lg_adj[0], dim=-1).item())
                                                else:
                                                    lg_in = d_lg_1d
                                                    if mask_tool_id is not None:
                                                        lg_in = d_lg_1d.clone()
                                                        lg_in[mask_tool_id] = float("-inf")
                                                    q_p = qwen4._filtered_full_probs(
                                                        lg_in,
                                                        eff_temp,
                                                        top_k,
                                                        top_p,
                                                        min_p,
                                                        rep_pen,
                                                        presence_penalty,
                                                        draft_pen_mask,
                                                    )
                                                    draft_q_probs.append(q_p)
                                                    d_id = int(
                                                        torch.multinomial(q_p, num_samples=1, generator=generator).item()
                                                    )

                                                draft_tokens.append(d_id)
                                                cur_d_tok = d_id
                                                if draft_pen_mask is not None:
                                                    draft_pen_mask[d_id] = True

                                        cand_tokens = [last_host_token_id] + draft_tokens
                                        orig_ple_hist = list(ple_state.token_history) if ple_state is not None else []
                                        before_kv_idx = int(past_key_values[0].index)
                                        if use_whole_verify:
                                            v_logits, v_argmax, v_hc, _, _, v_commit_fn = qwen4.model._run_whole_verify_graph_step(
                                                whole_graph_sig,
                                                cand_tokens,
                                                past_len,
                                                next_pos,
                                                past_key_values,
                                                ple_state,
                                                exec_dtype,
                                                whole_graph_kv_cap,
                                                self._counters,
                                                sink_len=sink_len,
                                            )
                                        else:
                                            v_logits, v_argmax, v_hc, v_commit_fn = qwen4.model._run_eager_verify_step(
                                                cand_tokens,
                                                past_key_values,
                                                ple_state,
                                                device,
                                                exec_dtype,
                                                next_pos=next_pos,
                                                counters=self._counters,
                                            )

                                        n_acc = 1
                                        emitted_this_step: list[int] = []
                                        if is_greedy:
                                            if not penalize and mask_tool_id is None:
                                                t_preds = [int(x) for x in v_argmax.tolist()]
                                            else:
                                                t_preds = []
                                                tmp_pen = (
                                                    penalty_mask.clone()
                                                    if (penalize and penalty_mask is not None)
                                                    else None
                                                )
                                                for j in range(verify_m):
                                                    if j > 0 and tmp_pen is not None:
                                                        tmp_pen[cand_tokens[j]] = True
                                                    lg_j = v_logits[j : j + 1].clone()
                                                    if mask_tool_id is not None:
                                                        lg_j[:, mask_tool_id] = float("-inf")
                                                    if tmp_pen is not None:
                                                        lg_j = torch.where(
                                                            tmp_pen.unsqueeze(0),
                                                            apply_penalty(lg_j, rep_pen, presence_penalty),
                                                            lg_j,
                                                        )
                                                    t_preds.append(int(torch.argmax(lg_j[0], dim=-1).item()))
                                            all_matched = True
                                            for j in range(draft_k):
                                                if t_preds[j] == draft_tokens[j]:
                                                    emitted_this_step.append(draft_tokens[j])
                                                    n_acc += 1
                                                else:
                                                    emitted_this_step.append(t_preds[j])
                                                    all_matched = False
                                                    break
                                            if all_matched:
                                                emitted_this_step.append(t_preds[draft_k])
                                        else:
                                            tmp_pen = (
                                                penalty_mask.clone()
                                                if (penalize and penalty_mask is not None)
                                                else None
                                            )
                                            all_matched = True
                                            for j in range(draft_k):
                                                if j > 0 and tmp_pen is not None:
                                                    tmp_pen[cand_tokens[j]] = True
                                                lg_j = v_logits[j]
                                                if mask_tool_id is not None or (parser.logprobs is not None and top_k <= 0):
                                                    lg_j = lg_j.clone()
                                                if mask_tool_id is not None:
                                                    lg_j[mask_tool_id] = float("-inf")
                                                p_j = qwen4._filtered_full_probs(
                                                    lg_j,
                                                    eff_temp,
                                                    top_k,
                                                    top_p,
                                                    min_p,
                                                    rep_pen,
                                                    presence_penalty,
                                                    tmp_pen,
                                                )
                                                q_j = draft_q_probs[j]
                                                d_tok = draft_tokens[j]
                                                p_d = float(p_j[d_tok].item())
                                                q_d = float(q_j[d_tok].item())
                                                accept_prob = 1.0 if q_d <= 0.0 else min(1.0, p_d / q_d)
                                                u = float(torch.rand((1,), device=device, generator=generator).item())
                                                if u <= accept_prob:
                                                    emitted_this_step.append(d_tok)
                                                    n_acc += 1
                                                else:
                                                    residual = (p_j - q_j).clamp_min(0.0)
                                                    r_sum = float(residual.sum().item())
                                                    dist = (residual / r_sum) if r_sum > 1e-8 else p_j
                                                    t_fix = int(
                                                        torch.multinomial(dist, num_samples=1, generator=generator).item()
                                                    )
                                                    emitted_this_step.append(t_fix)
                                                    all_matched = False
                                                    break
                                            if all_matched:
                                                if tmp_pen is not None:
                                                    tmp_pen[cand_tokens[draft_k]] = True
                                                lg_b = v_logits[draft_k]
                                                if mask_tool_id is not None or (parser.logprobs is not None and top_k <= 0):
                                                    lg_b = lg_b.clone()
                                                if mask_tool_id is not None:
                                                    lg_b[mask_tool_id] = float("-inf")
                                                p_bonus = qwen4._filtered_full_probs(
                                                    lg_b,
                                                    eff_temp,
                                                    top_k,
                                                    top_p,
                                                    min_p,
                                                    rep_pen,
                                                    presence_penalty,
                                                    tmp_pen,
                                                )
                                                t_bonus = int(
                                                    torch.multinomial(p_bonus, num_samples=1, generator=generator).item()
                                                )
                                                emitted_this_step.append(t_bonus)

                                        step_stopped = False
                                        kept_emit: list[int] = []
                                        for tok in emitted_this_step:
                                            if len(generated_token_ids) + len(kept_emit) >= eff_max_tokens:
                                                step_stopped = True
                                                break
                                            if parser.logprobs is not None and tok not in self._decode_skip_ids:
                                                parser.logprobs.record(v_logits[len(kept_emit)], tok)
                                            kept_emit.append(tok)
                                            if tok in self._stop_token_ids:
                                                step_stopped = True
                                                break
                                            if spans is not None:
                                                spans.advance(self._decode_ids([tok]))
                                                if spans.active:
                                                    break
                                        eff_n_acc = len(kept_emit)

                                        if eff_n_acc < verify_m:
                                            mtp_rollbacks += 1
                                        # Handle both PR #18529 (_rollback: rollback-only) and PR #18554 (_commit: rollback+advance).
                                        if (
                                            use_block_verify
                                            or eff_n_acc < verify_m
                                            or getattr(v_commit_fn, "__name__", "") != "_rollback"
                                        ):
                                            v_commit_fn(eff_n_acc)
                                        del v_commit_fn
                                        if int(past_key_values[0].index) == before_kv_idx:
                                            for kv_item in past_key_values:
                                                kv_item.advance(eff_n_acc)
                                            if ple_state is not None:
                                                ple_state.advance(eff_n_acc)
                                                keep_hist = max(0, int(cfg.ngram_size) - 1)
                                                ple_state.token_history = (
                                                    (orig_ple_hist + cand_tokens[:eff_n_acc])[-keep_hist:]
                                                    if keep_hist > 0
                                                    else []
                                                )
                                        committed_token_ids.extend(cand_tokens[:eff_n_acc])

                                        mtp_kept = min(eff_n_acc, draft_k)
                                        mtp_kv.index = mtp_pos_start + mtp_kept
                                        if eff_n_acc == verify_m and not step_stopped:
                                            sync_kv_pos = int(mtp_kv.index)
                                            sync_rope_pos = next_pos + draft_k
                                            sync_limit = (
                                                min(int(mtp_graph_sig[3]), indexer_dense_limit)
                                                if (use_whole_verify and mtp_graph_sig is not None)
                                                else int(mtp_kv.capacity)
                                            )
                                            if sync_kv_pos < sync_limit:
                                                sync_hc = v_hc[:, draft_k - 1 : draft_k, :, :].contiguous()
                                                if use_whole_verify and mtp_graph_sig is not None:
                                                    qwen4._run_mtp_kv_sync_graph_step(
                                                        mtp_graph_sig,
                                                        cand_tokens[draft_k],
                                                        sync_hc,
                                                        sync_kv_pos,
                                                        sync_rope_pos,
                                                        mtp_kv,
                                                        exec_dtype,
                                                    )
                                                    mtp_kv.advance(1)
                                                else:
                                                    sync_tok = torch.tensor([cand_tokens[draft_k]], dtype=torch.long, device=device)
                                                    with qwen4._mtp_tail(sync_hc, mtp_kv) as sync_sig:
                                                        if sync_sig is not None:
                                                            qwen4._run_mtp_graph(
                                                                sync_sig,
                                                                sync_tok,
                                                                sync_hc,
                                                                sync_rope_pos,
                                                                mtp_kv,
                                                                0,
                                                                self._counters,
                                                            )
                                                        else:
                                                            qwen4._run_eager_mtp_kv_sync_step(
                                                                cand_tokens[draft_k],
                                                                sync_hc,
                                                                sync_rope_pos,
                                                                mtp_kv,
                                                                device,
                                                                exec_dtype,
                                                            )
                                            else:
                                                mtp_active = False

                                        token_id = kept_emit[-1]
                                        last_host_token_id = token_id
                                        anchor_hc = v_hc[:, eff_n_acc - 1 : eff_n_acc, :, :].clone()
                                        if penalty_mask is not None:
                                            for tok in kept_emit:
                                                penalty_mask[tok] = True
                                        generated_token_ids.extend(kept_emit)
                                        for tok in kept_emit:
                                            _track_think(tok)
                                            if grammar_fsm is not None:
                                                grammar_fsm.on_token(tok)
                                        next_pos += eff_n_acc
                                        step += 1

                                        mtp_steps += 1
                                        mtp_draft_total += draft_k
                                        mtp_draft_accepted += max(0, eff_n_acc - 1)
                                        mtp_emitted_total += eff_n_acc

                                        if mtp_adaptive:
                                            mtp_ewma_tau = 0.85 * mtp_ewma_tau + 0.15 * float(eff_n_acc)
                                            if mtp_steps >= 8 and mtp_ewma_tau < mtp_breakeven:
                                                mtp_active = False
                                                mtp_paused_adaptive = True

                                        if on_event is not None or stop_seqs:
                                            decoded = (
                                                assistant_prefill + self._decode_ids(generated_token_ids)
                                            ).rstrip("\ufffd")
                                            evs = parser.feed(decoded, final=False)
                                            if on_event is not None:
                                                for kind, payload in evs:
                                                    on_event(kind, payload)
                                            if parser.stopped:
                                                interrupted_by_stop = True
                                                break
                                        if step_stopped:
                                            break
                                        continue

                                    # Path B: M=1 Whole-Model CUDA Graph OR Duck-Typed 12 GB Split-Layer Slab Graph
                                    sync_span = (
                                        span_active and mtp_active and past_len >= min_graph_past
                                        and past_len + 2 <= max_graph_past and mtp_graph_sig is not None
                                        and mtp_kv.index < min(int(mtp_graph_sig[3]), indexer_dense_limit)
                                    )
                                    if not sync_span:
                                        mtp_aligned = False
                                        mtp_active = False
                                    if pending_graph_out is not None or (
                                        (whole_graph_sig is not None or slab_graph_sig is not None)
                                        and past_len >= min_graph_past
                                        and past_len < max_graph_past
                                    ):
                                        if pending_graph_out is not None:
                                            static_logits, static_next_tok = pending_graph_out
                                            if pending_committed_tok is not None:
                                                committed_token_ids.append(pending_committed_tok)
                                            pending_graph_out = None
                                            pending_committed_tok = None
                                        else:
                                            if sync_span:
                                                # Only the verify graph exposes the hidden state needed to resume drafting.
                                                # Its minimum width is two. Commit just the first target position.
                                                qwen4._run_mtp_kv_sync_graph_step(
                                                    mtp_graph_sig, last_host_token_id, anchor_hc, mtp_kv.index,
                                                    next_pos, mtp_kv, exec_dtype,
                                                )
                                                mtp_kv.advance(1)
                                                before_span_idx = int(past_key_values[0].index)
                                                v_logits, _, v_hc, _, _, v_commit = qwen4.model._run_whole_verify_graph_step(
                                                    whole_graph_sig, [last_host_token_id] * 2, past_len, next_pos,
                                                    past_key_values, ple_state, exec_dtype, whole_graph_kv_cap,
                                                    self._counters, sink_len=sink_len,
                                                )
                                                v_commit(1)
                                                del v_commit
                                                if int(past_key_values[0].index) == before_span_idx:
                                                    for kv_item in past_key_values:
                                                        kv_item.advance(1)
                                                    if ple_state is not None:
                                                        ple_state.advance(1)
                                                        keep_hist = max(0, int(cfg.ngram_size) - 1)
                                                        history = ple_state.token_history + [last_host_token_id]
                                                        ple_state.token_history = history[-keep_hist:] if keep_hist else []
                                                static_logits = v_logits[:1]
                                                anchor_hc = v_hc[:, :1].clone()
                                            elif whole_graph_sig is not None:
                                                static_logits, static_next_tok = qwen4.model._run_whole_model_graph_step(
                                                    whole_graph_sig,
                                                    last_host_token_id,
                                                    past_len,
                                                    past_len + 1,
                                                    next_pos,
                                                    past_key_values,
                                                    ple_state,
                                                    exec_dtype,
                                                    whole_graph_kv_cap,
                                                    self._counters,
                                                    sink_len=sink_len,
                                                )[:2]
                                            else:
                                                assert slab_graph_sig is not None
                                                slab_graph_used = True
                                                try:
                                                    static_logits, static_next_tok = qwen4.model._run_slab_graph_step(
                                                        slab_graph_sig,
                                                        last_host_token_id,
                                                        past_len,
                                                        past_len + 1,
                                                        next_pos,
                                                        past_key_values,
                                                        ple_state,
                                                        exec_dtype,
                                                        whole_graph_kv_cap,
                                                        self._counters,
                                                        sink_len=sink_len,
                                                    )[:2]
                                                except TypeError:
                                                    static_logits, static_next_tok = qwen4.model._run_slab_graph_step(
                                                        slab_graph_sig,
                                                        last_host_token_id,
                                                        past_len,
                                                        past_len + 1,
                                                        next_pos,
                                                        past_key_values,
                                                        ple_state,
                                                        exec_dtype,
                                                        whole_graph_kv_cap,
                                                        self._counters,
                                                    )[:2]
                                            if not sync_span:
                                                for kv_item in past_key_values:
                                                    kv_item.advance(1)
                                                if ple_state is not None:
                                                    ple_state.advance(1)
                                            committed_token_ids.append(last_host_token_id)

                                        if force_close_think and self._close_think_token_id is not None:
                                            token_id = int(self._close_think_token_id)
                                            in_thinking = False
                                            thinking_cap_hit = True
                                            if penalty_mask is not None:
                                                penalty_mask[token_id] = True
                                        elif (
                                            is_greedy
                                            and not penalize
                                            and mask_tool_id is None
                                            and not grammar_active
                                            and not span_active
                                        ):
                                            token_id = int(static_next_tok[0, 0].item())
                                        else:
                                            if span_active:
                                                step_logits = self._mask_span(spans, static_logits)
                                                if spans.stopped:
                                                    break
                                            else:
                                                step_logits = static_logits.clone()
                                            if mask_tool_id is not None:
                                                step_logits[:, mask_tool_id] = float("-inf")
                                            if grammar_active and grammar_fsm is not None:
                                                step_logits = grammar_fsm.apply_mask(step_logits)
                                            next_tok = qwen4.sample_token(
                                                step_logits,
                                                eff_temp,
                                                top_k,
                                                top_p,
                                                min_p,
                                                rep_pen,
                                                [],
                                                generator,
                                                do_sample=do_sample,
                                                presence_penalty=presence_penalty,
                                                penalty_mask=penalty_mask,
                                            )
                                            decode_tokens.copy_(next_tok)
                                            if penalty_mask is not None:
                                                penalty_mask.index_fill_(0, decode_tokens[0], True)
                                            token_id = int(decode_tokens[0].item())
                                        if grammar_fsm is not None:
                                            grammar_fsm.on_token(token_id)

                                        if parser.logprobs is not None and token_id not in self._decode_skip_ids:
                                            parser.logprobs.record(static_logits, token_id)

                                        # Pipeline next step's captured whole-model graph before host decode/SSE flush
                                        next_step_past = int(past_key_values[0].index)
                                        if (
                                            token_id not in self._stop_token_ids
                                            and not sync_span
                                            and (len(generated_token_ids) + 1) < eff_max_tokens
                                            and whole_graph_sig is not None
                                            and qwen4.model._whole_graph is not None
                                            and next_step_past < max_graph_past
                                            and (cancel_event is None or not cancel_event.is_set())
                                            and not self._is_comfy_prompt_running()
                                        ):
                                            pending_graph_out = qwen4.model._run_whole_model_graph_step(
                                                whole_graph_sig,
                                                token_id,
                                                next_step_past,
                                                next_step_past + 1,
                                                next_pos + 1,
                                                past_key_values,
                                                ple_state,
                                                exec_dtype,
                                                whole_graph_kv_cap,
                                                self._counters,
                                                sink_len=sink_len,
                                            )[:2]
                                            for kv_item in past_key_values:
                                                kv_item.advance(1)
                                            if ple_state is not None:
                                                ple_state.advance(1)
                                            pending_committed_tok = token_id
                                    else:
                                        # Path C: DynamicVRAM Block CUDA Graphs + CLOCK Slab OR Sparse QSA (> indexer_budget)
                                        _exit_whole_graph_stack()
                                        decode_tokens.fill_(last_host_token_id)
                                        embed = qwen4.model.embed_tokens
                                        if (
                                            hasattr(embed, "_v")
                                            and getattr(embed, "weight_lowvram_function", None) is None
                                            and len(getattr(embed, "weight_function", ())) == 0
                                            and callable(getattr(embed, "host_rows", None))
                                            and comfy.ops.vbar_above_watermark(embed)
                                        ):
                                            step_embeds = embed.host_rows(decode_tokens, out_dtype=exec_dtype)
                                        else:
                                            try:
                                                step_embeds = embed(decode_tokens, out_dtype=exec_dtype)
                                            except TypeError:
                                                step_embeds = embed(decode_tokens).to(exec_dtype)
                                        step_pos_ids = torch.tensor([[next_pos]], device=device)
                                        use_tail_graph = bool(
                                            device.type == "cuda"
                                            and getattr(qwen4.model, "enable_block_cuda_graphs", False)
                                            and not comfy.model_management.args.disable_cuda_graphs
                                            and hasattr(qwen4.model, "_run_tail_step")
                                        )
                                        greedy_fast_tail = bool(
                                            is_greedy
                                            and not penalize
                                            and mask_tool_id is None
                                            and not grammar_active
                                            and not span_active
                                            and parser.logprobs is None
                                        )
                                        tail_out = None
                                        if use_tail_graph:
                                            fwd_tag, res_hc_out, past_key_values = qwen4.model.forward(
                                                None,
                                                embeds=step_embeds,
                                                attention_mask=None,
                                                past_key_values=past_key_values,
                                                position_ids=step_pos_ids,
                                                input_ids=decode_tokens if cfg.ple_layer_idx >= 0 else None,
                                                ple_state=ple_state,
                                                host_token_ids=[last_host_token_id],
                                                skip_final_pre_mix=True,
                                                run_fast_tail=True,
                                                tail_greedy_only=greedy_fast_tail,
                                            )
                                            if fwd_tag == "fast_tail":
                                                tail_out = res_hc_out
                                            else:
                                                tail_ctx = getattr(qwen4.model, "_last_decode_tail_ctx", None)
                                                if tail_ctx is not None:
                                                    t_slot, t_key, t_shared = tail_ctx
                                                    tail_out = qwen4.model._run_tail_step(
                                                        res_hc_out,
                                                        greedy_only=greedy_fast_tail,
                                                        counters=self._counters,
                                                        tail_slot=t_slot,
                                                        shared_key=t_key,
                                                        shared=t_shared,
                                                    )
                                                else:
                                                    tail_out = qwen4.model._run_tail_step(
                                                        res_hc_out,
                                                        greedy_only=greedy_fast_tail,
                                                        counters=self._counters,
                                                    )
                                            if tail_out is None:
                                                x_step, _ = qwen4.model.hyper_connection_mixer.pre_mix(res_hc_out)
                                            else:
                                                x_step = None
                                            del res_hc_out
                                        else:
                                            x_step, _, past_key_values = qwen4.model.forward(
                                                None,
                                                embeds=step_embeds,
                                                attention_mask=None,
                                                past_key_values=past_key_values,
                                                position_ids=step_pos_ids,
                                                input_ids=decode_tokens if cfg.ple_layer_idx >= 0 else None,
                                                ple_state=ple_state,
                                                host_token_ids=[last_host_token_id],
                                            )
                                        committed_token_ids.append(last_host_token_id)
                                        if force_close_think and self._close_think_token_id is not None:
                                            token_id = int(self._close_think_token_id)
                                            in_thinking = False
                                            thinking_cap_hit = True
                                            if penalty_mask is not None:
                                                penalty_mask[token_id] = True
                                            if grammar_fsm is not None:
                                                grammar_fsm.on_token(token_id)
                                            if parser.logprobs is not None:
                                                parser.logprobs.offset += len("</think>")
                                            del x_step, step_embeds, step_pos_ids
                                        elif tail_out is not None and greedy_fast_tail:
                                            token_id = int(tail_out[1].reshape(-1)[0].item())
                                            if grammar_fsm is not None:
                                                grammar_fsm.on_token(token_id)
                                            del tail_out, x_step, step_embeds, step_pos_ids
                                        else:
                                            step_logits = (
                                                tail_out[0]
                                                if (tail_out is not None and tail_out[0].numel() > 0)
                                                else qwen4.logits(x_step)[:, -1]
                                            )
                                            if parser.logprobs is not None:
                                                target_logits = step_logits.clone() if do_sample and top_k <= 0 else step_logits
                                            if span_active:
                                                step_logits = self._mask_span(spans, step_logits)
                                                if spans.stopped:
                                                    break
                                            if mask_tool_id is not None:
                                                step_logits = step_logits.clone()
                                                step_logits[:, mask_tool_id] = float("-inf")
                                            if grammar_fsm is not None and grammar_fsm.active:
                                                step_logits = grammar_fsm.apply_mask(step_logits)
                                            next_tok = qwen4.sample_token(
                                                step_logits,
                                                eff_temp,
                                                top_k,
                                                top_p,
                                                min_p,
                                                rep_pen,
                                                [],
                                                generator,
                                                do_sample=do_sample,
                                                presence_penalty=presence_penalty,
                                                penalty_mask=penalty_mask,
                                            )
                                            decode_tokens.copy_(next_tok)
                                            if penalty_mask is not None:
                                                penalty_mask.index_fill_(0, decode_tokens[0], True)
                                            token_id = int(decode_tokens[0].item())
                                            if grammar_fsm is not None:
                                                grammar_fsm.on_token(token_id)
                                            if parser.logprobs is not None:
                                                if token_id not in self._decode_skip_ids:
                                                    parser.logprobs.record(target_logits, token_id)
                                                del target_logits
                                            del next_tok, step_logits, x_step, step_embeds, step_pos_ids

                                if spans is not None:
                                    spans.advance(self._decode_ids([token_id]))
                                _track_think(token_id)
                                last_host_token_id = token_id
                                next_pos += 1
                                step += 1
                                generated_token_ids.append(token_id)

                                if token_id in self._stop_token_ids:
                                    break

                                if on_event is not None or stop_seqs:
                                    decoded = (assistant_prefill + self._decode_ids(generated_token_ids)).rstrip(
                                        "\ufffd"
                                    )
                                    evs = parser.feed(decoded, final=False)
                                    if on_event is not None:
                                        for kind, payload in evs:
                                            on_event(kind, payload)
                                    if parser.stopped:
                                        interrupted_by_stop = True
                                        break
                    finally:
                        if pending_committed_tok is not None:
                            committed_token_ids.append(pending_committed_tok)
                            pending_committed_tok = None
                        _exit_whole_graph_stack()
                        comfy.model_prefetch.cleanup_prefetch_queues()

                # Snapshot B: Post-decode multi-turn state for next turn reuse
                if (
                    save_to_prefix_cache
                    and self.prefix_cache.max_slots > 0
                    and not interrupted_by_client
                    and len(committed_token_ids) >= 2
                ):
                    committed_len = int(past_key_values[0].index)
                    expected_len = prompt_tokens + len(committed_token_ids)
                    if committed_len == expected_len:
                        full_keys = prompt_keys + tuple(committed_token_ids)
                        self.prefix_cache.save(
                            full_keys,
                            cache,
                            mtp_kv=mtp_kv if (mtp_aligned and anchor_hc is not None) else None,
                            last_res_hc=anchor_hc if mtp_aligned else None,
                        )

        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end

        hit_eos = bool(generated_token_ids and generated_token_ids[-1] in self._stop_token_ids)
        clean_ids = [t for t in generated_token_ids if t not in self._stop_token_ids]
        full_decoded = assistant_prefill + self._decode_ids(clean_ids)

        if on_event is not None or parser.logprobs is not None:
            evs = parser.feed(full_decoded, final=True)
            if on_event is not None:
                for kind, payload in evs:
                    on_event(kind, payload)

        # Final structured extraction for non-streaming response & usage details
        final_parser = IncrementalStreamParser(
            started_in_thinking=started_in_thinking,
            parse_thinking=parse_thinking,
            parse_tools=parse_tools,
            param_schemas=param_schemas,
            stop_seqs=stop_seqs,
        )
        final_events = final_parser.feed(full_decoded, final=True)
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for kind, payload in final_events:
            if kind == "reasoning_content":
                reasoning_parts.append(str(payload))
            elif kind == "content":
                content_parts.append(str(payload))
            elif kind == "tool_call":
                tool_calls.append(
                    {
                        "id": payload["id"],
                        "type": "function",
                        "function": payload["function"],
                    }
                )

        reasoning_text = "".join(reasoning_parts)
        content_text = "".join(content_parts)
        if tool_calls and not content_text.strip():
            content_text = ""

        reasoning_tokens = 0
        if reasoning_text and self._hf_tokenizer is not None:
            try:
                reasoning_tokens = len(self._hf_tokenizer.encode(reasoning_text, add_special_tokens=False))
            except Exception:
                reasoning_tokens = 0

        n_comp = len(generated_token_ids)
        if spans is not None and spans.stopped:
            finish_reason = "constraint_aborted"
        elif tool_calls:
            finish_reason = "tool_calls"
        elif interrupted_by_stop or hit_eos:
            finish_reason = "stop"
        elif n_comp >= eff_max_tokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        ttft_s = max(t_first - t0, 1e-6)
        decode_s = max(t_end - t_first, 1e-6)
        total_s = max(t_end - t0, 1e-6)
        decode_tok_s = ((n_comp - 1) / decode_s) if n_comp > 1 else (n_comp / total_s)
        cdict = self._counters.as_dict() if self._counters is not None else {}
        slab_hits_d = int(cdict.get("expert_slab_hits", 0)) - int(c_pre.get("expert_slab_hits", 0))
        slab_misses_d = int(cdict.get("expert_slab_misses", 0)) - int(c_pre.get("expert_slab_misses", 0))
        slab_evictions_d = int(cdict.get("expert_slab_evictions", 0)) - int(c_pre.get("expert_slab_evictions", 0))
        slab_total_d = slab_hits_d + slab_misses_d
        block_captures_d = int(cdict.get("graph_block_captures", 0)) - int(c_pre.get("graph_block_captures", 0))
        block_replays_d = int(cdict.get("graph_block_replays", 0)) - int(c_pre.get("graph_block_replays", 0))
        tail_replays_d = int(cdict.get("tail_graph_replays", 0)) - int(c_pre.get("tail_graph_replays", 0))
        slab_banks_now = qwen4._slab_banks() if callable(getattr(qwen4, "_slab_banks", None)) else []
        slab_slots_total = sum(int(getattr(b, "capacity", 0)) for b in slab_banks_now)

        return {
            **({"constraint_telemetry": spans.telemetry} if spans is not None else {}),
            **({"logprobs": {"content": parser.logprobs.content if content_text else []}} if parser.logprobs is not None else {}),
            "content": content_text,
            "reasoning_content": reasoning_text,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": n_comp,
                "total_tokens": prompt_tokens + n_comp,
                "prompt_tokens_details": {
                    "cached_tokens": cached_tokens,
                },
                "completion_tokens_details": {
                    "reasoning_tokens": reasoning_tokens,
                },
            },
            "timings": {
                "ttft_s": round(ttft_s, 4),
                "decode_s": round(decode_s, 4),
                "decode_tok_s": round(decode_tok_s, 2),
                "total_s": round(total_s, 4),
                "cached_tokens": cached_tokens,
                "suffix_tokens": prompt_tokens - cached_tokens,
                "root_prefix_tokens": root_prefix_len,
                "whole_graph_replays": int(cdict.get("whole_graph_replays", 0)),
                "whole_graph_captures": int(cdict.get("whole_graph_captures", 0)),
                "block_graph_captures": block_captures_d,
                "block_graph_replays": block_replays_d,
                "tail_graph_replays": tail_replays_d,
                "slab_graph_used": slab_graph_used or bool(slab_slots_total > 0 and block_replays_d > 0),
                "slab_layers": len(slab_banks_now),
                "slab_slots_total": slab_slots_total,
                "expert_slab_hits": slab_hits_d,
                "expert_slab_misses": slab_misses_d,
                "expert_slab_evictions": slab_evictions_d,
                "expert_slab_hit_rate": round(slab_hits_d / slab_total_d, 4) if slab_total_d > 0 else 0.0,
                "batched": False,
                "batch_size_peak": 1,
                "mtp_mode": mtp_mode_label if mtp_capable else "off",
                "mtp_steps": mtp_steps,
                "mtp_tau": round(mtp_emitted_total / mtp_steps, 3) if mtp_steps > 0 else 1.0,
                "mtp_accept_rate": round(mtp_draft_accepted / mtp_draft_total, 4) if mtp_draft_total > 0 else 0.0,
                "mtp_rollbacks": mtp_rollbacks,
                "mtp_paused_adaptive": mtp_paused_adaptive,
                "thinking_cap_hit": thinking_cap_hit,
                "thinking_max_tokens": think_cap,
            },
        }

    def _run_generic_sync(
        self,
        *,
        prompt_text: str,
        images: list[LoadedImage],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        seed: int,
        stop_seqs: list[str],
        started_in_thinking: bool,
        parse_thinking: bool,
        parse_tools: bool,
        param_schemas: dict[str, dict[str, str]],
        assistant_prefill: str = "",
        on_event: Optional[Callable[[str, Any], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        trace_ctx: Optional[HotTraceContext] = None,
    ) -> dict[str, Any]:
        """Generic fallback for non-Qwen4 ComfyUI text encoders (Qwen3.5, Llama, Gemma, etc.)."""
        t0 = time.perf_counter()
        patcher = getattr(self._clip, "patcher", None)
        device = (
            patcher.load_device
            if patcher is not None and getattr(patcher, "load_device", None) is not None
            else torch.device("cpu")
        )
        if trace_ctx is None:
            trace_ctx = HotTraceContext(enabled=False, device=device)
        else:
            trace_ctx.bind_device(device)

        raw_tensors = [im.tensor for im in images]
        tok_kwargs: dict[str, Any] = {}
        if raw_tensors:
            tok_kwargs["images"] = raw_tensors
        try:
            tok_dict = self._clip.tokenize(prompt_text, skip_template=True, **tok_kwargs)
        except TypeError:
            tok_dict = self._clip.tokenize(prompt_text, **tok_kwargs)

        tokens_seq = next(iter(tok_dict.values())) if isinstance(tok_dict, dict) else tok_dict
        prompt_tokens = len(tokens_seq[0]) if tokens_seq else 0

        with trace_ctx.range("openai.request"), trace_ctx.hot_decode_window():
            generated_token_ids = list(
                self._clip.generate(
                    tok_dict,
                    do_sample=temperature > 1e-6,
                    max_length=int(max_tokens),
                    temperature=max(temperature, 1e-5),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    min_p=float(min_p),
                    repetition_penalty=float(repetition_penalty),
                    seed=int(seed),
                    presence_penalty=float(presence_penalty),
                )
            )

        t_end = time.perf_counter()
        clean_ids = [int(t) for t in generated_token_ids if int(t) not in self._stop_token_ids]
        full_decoded = assistant_prefill + self._decode_ids(clean_ids)

        final_parser = IncrementalStreamParser(
            started_in_thinking=started_in_thinking,
            parse_thinking=parse_thinking,
            parse_tools=parse_tools,
            param_schemas=param_schemas,
            stop_seqs=stop_seqs,
        )
        events = final_parser.feed(full_decoded, final=True)
        if on_event is not None:
            for kind, payload in events:
                on_event(kind, payload)

        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for kind, payload in events:
            if kind == "reasoning_content":
                reasoning_parts.append(str(payload))
            elif kind == "content":
                content_parts.append(str(payload))
            elif kind == "tool_call":
                tool_calls.append(
                    {
                        "id": payload["id"],
                        "type": "function",
                        "function": payload["function"],
                    }
                )

        reasoning_text = "".join(reasoning_parts)
        content_text = "".join(content_parts)
        if tool_calls and not content_text.strip():
            content_text = ""

        n_comp = len(generated_token_ids)
        finish_reason = "tool_calls" if tool_calls else ("length" if n_comp >= max_tokens else "stop")
        total_s = max(t_end - t0, 1e-6)
        return {
            "content": content_text,
            "reasoning_content": reasoning_text,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": n_comp,
                "total_tokens": prompt_tokens + n_comp,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0},
            },
            "timings": {
                "ttft_s": round(total_s, 4),
                "decode_s": round(total_s, 4),
                "decode_tok_s": round(n_comp / total_s, 2),
                "total_s": round(total_s, 4),
                "cached_tokens": 0,
                "suffix_tokens": prompt_tokens,
                "root_prefix_tokens": 0,
                "whole_graph_replays": 0,
                "whole_graph_captures": 0,
            },
        }

    def run_generation_sync(self, *, requested_model: Optional[str], **kwargs: Any) -> tuple[str, dict[str, Any]]:
        model_id = self.ensure_model_loaded(requested_model)
        if _is_qwen4_transformer(self._transformer):
            result = self._run_qwen4_sync(**kwargs)
        else:
            if kwargs.get("top_logprobs") is not None or kwargs.get("constrained_spans") is not None:
                raise OpenAIAPIError(400, "This model does not expose target logits for logprobs or constrained_spans.")
            generic_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in (
                    "prompt_text",
                    "images",
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "repetition_penalty",
                    "presence_penalty",
                    "seed",
                    "stop_seqs",
                    "started_in_thinking",
                    "parse_thinking",
                    "parse_tools",
                    "param_schemas",
                    "assistant_prefill",
                    "on_event",
                    "cancel_event",
                    "trace_ctx",
                )
            }
            result = self._run_generic_sync(**generic_kwargs)
        return model_id, result


# ---------------------------------------------------------------------------
# aiohttp Route Registration (GET /v1/models, POST /v1/chat/completions, POST /v1/completions)
# ---------------------------------------------------------------------------
def _parse_stop_seqs(stop_val: Any) -> list[str]:
    if stop_val is None:
        return []
    if isinstance(stop_val, str):
        return [stop_val] if stop_val else []
    if isinstance(stop_val, list):
        return [str(s) for s in stop_val if isinstance(s, str) and s]
    raise OpenAIAPIError(400, "'stop' must be a string or list of strings.")


def _parse_bool_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _listen_has_non_loopback(listen_arg: Optional[str]) -> bool:
    if not listen_arg:
        return False
    for raw_host in str(listen_arg).split(","):
        host = raw_host.strip()
        if not host:
            continue
        if host.lower() == "localhost":
            continue
        try:
            if not ipaddress.ip_address(host).is_loopback:
                return True
        except ValueError:
            return True
    return False


class OpenAIRoutes:
    """ComfyUI native OpenAI-compatible HTTP route controller."""

    def __init__(
        self,
        prompt_server: Any = None,
        *,
        manager: Optional[OpenAIModelManager] = None,
        api_key: Optional[str] = None,
        trace_factory: Optional[Callable[[bool, Optional[bool]], HotTraceContext]] = None,
    ) -> None:
        self.prompt_server = prompt_server
        self.manager = manager or OpenAIModelManager(
            prompt_server=prompt_server,
            default_model=getattr(args, "openai_default_model", None),
            max_seq_len=getattr(args, "openai_max_seq_len", 28672),
            prefix_cache_slots=getattr(args, "openai_prefix_cache_slots", 8),
            prefix_cache_dir=getattr(args, "openai_prefix_cache_dir", None),
            prefix_cache_disk_mb=getattr(args, "openai_prefix_cache_disk_mb", 2048),
            mtp_path=getattr(args, "openai_mtp_path", None),
            mtp_mode=getattr(args, "openai_mtp_mode", "auto"),
            mtp_k=getattr(args, "openai_mtp_k", 3),
            max_batch_size=getattr(args, "openai_max_batch_size", DEFAULT_MAX_BATCH_SIZE),
            batch_kv_cap=getattr(args, "openai_batch_kv_cap", DEFAULT_BATCH_KV_CAP),
        )
        self._explicit_api_key = api_key
        self._trace_factory = trace_factory
        atexit.register(self.manager.close)

    def _effective_api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key.strip()
        cli_key = getattr(args, "openai_api_key", None)
        if cli_key:
            return str(cli_key).strip()
        return os.environ.get("COMFY_OPENAI_API_KEY", "").strip()

    def _verify_auth(self, request: web.Request) -> None:
        expected = self._effective_api_key()
        if not expected:
            return
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            raise OpenAIAPIError(
                401,
                "Missing or invalid Authorization Bearer token.",
                err_type="authentication_error",
                code="invalid_api_key",
            )
        provided = auth_header[7:].strip()
        if not hmac.compare_digest(provided, expected):
            raise OpenAIAPIError(
                401,
                "Invalid API key provided.",
                err_type="authentication_error",
                code="invalid_api_key",
            )

    def _build_trace_ctx(self, body: dict[str, Any], extra: dict[str, Any]) -> HotTraceContext:
        nvtx_trace = bool(
            body.get("nvtx_trace")
            if body.get("nvtx_trace") is not None
            else extra.get("nvtx_trace", _parse_bool_env("COMFY_OPENAI_NVTX_TRACE"))
        )
        cuda_prof = body.get("cuda_profiler_range")
        if cuda_prof is None and "cuda_profiler_range" in extra:
            cuda_prof = extra.get("cuda_profiler_range")
        cuda_prof_opt = None if cuda_prof is None else bool(cuda_prof)
        if self._trace_factory is not None:
            return self._trace_factory(nvtx_trace, cuda_prof_opt)
        return HotTraceContext(enabled=nvtx_trace, cuda_profiler_range=cuda_prof_opt)

    def register_routes(self, app: web.Application) -> None:
        async def _on_shutdown(_app: web.Application) -> None:
            self.manager.close()

        app.on_shutdown.append(_on_shutdown)
        if not self._effective_api_key() and _listen_has_non_loopback(getattr(args, "listen", "127.0.0.1")):
            logger.warning(
                "[OpenAI API] --enable-openai-api is active on non-loopback --listen=%s without "
                "--openai-api-key or COMFY_OPENAI_API_KEY. Set an API key before exposing this server.",
                getattr(args, "listen", ""),
            )

        routes = web.RouteTableDef()

        @routes.get("/v1/health")
        async def health(request: web.Request) -> web.StreamResponse:
            try:
                self._verify_auth(request)
                return web.json_response(
                    {
                        "status": "ok",
                        "model": self.manager._loaded_model_id,
                        "loaded": self.manager._clip is not None,
                        "mtp_loaded": self.manager._mtp_loaded,
                        "mtp_checkpoint": (
                            os.path.basename(self.manager._mtp_loaded_path)
                            if self.manager._mtp_loaded_path
                            else None
                        ),
                        "mtp_mode": self.manager.mtp_mode,
                        "mtp_k": self.manager.mtp_k,
                        "max_seq_len": self.manager.max_seq_len,
                        "batched_decode": self.manager.batched_stats(),
                        "prefix_cache": self.manager.prefix_cache.stats(),
                        "vision_cache_slots": len(self.manager.vision_cache),
                        "evictions": self.manager._eviction_count,
                    }
                )
            except OpenAIAPIError as err:
                return err.to_response()

        @routes.get("/v1/models")
        async def list_models(request: web.Request) -> web.StreamResponse:
            try:
                self._verify_auth(request)
                return web.json_response({"object": "list", "data": self.manager.list_available_models()})
            except OpenAIAPIError as err:
                return err.to_response()

        @routes.post("/v1/chat/completions")
        async def chat_completions(request: web.Request) -> web.StreamResponse:
            try:
                self._verify_auth(request)
                try:
                    body = await request.json()
                except Exception as exc:
                    raise OpenAIAPIError(400, f"Invalid JSON request body: {exc}") from exc
                if not isinstance(body, dict):
                    raise OpenAIAPIError(400, "Request body must be a JSON object.")
                return await self._handle_chat_completions(request, body)
            except OpenAIAPIError as err:
                return err.to_response()
            except Exception as exc:
                logger.exception("Unhandled error in /v1/chat/completions")
                return OpenAIAPIError(500, str(exc), err_type="server_error").to_response()

        @routes.post("/v1/completions")
        async def completions(request: web.Request) -> web.StreamResponse:
            try:
                self._verify_auth(request)
                try:
                    body = await request.json()
                except Exception as exc:
                    raise OpenAIAPIError(400, f"Invalid JSON request body: {exc}") from exc
                if not isinstance(body, dict):
                    raise OpenAIAPIError(400, "Request body must be a JSON object.")
                return await self._handle_completions(request, body)
            except OpenAIAPIError as err:
                return err.to_response()
            except Exception as exc:
                logger.exception("Unhandled error in /v1/completions")
                return OpenAIAPIError(500, str(exc), err_type="server_error").to_response()

        app.add_routes(routes)
        logger.info(
            "OpenAI-compatible API routes registered: /v1/health, /v1/models, /v1/chat/completions, /v1/completions"
        )

    async def _handle_chat_completions(self, request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise OpenAIAPIError(400, "'messages' must be a non-empty list.")

        extra = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}
        body_ctk = body.get("chat_template_kwargs")
        if body_ctk is not None and not isinstance(body_ctk, dict):
            raise OpenAIAPIError(400, "'chat_template_kwargs' must be a JSON object.")
        extra_ctk = extra.get("chat_template_kwargs")
        if extra_ctk is not None and not isinstance(extra_ctk, dict):
            raise OpenAIAPIError(400, "'chat_template_kwargs' must be a JSON object.")
        chat_template_kwargs: dict[str, Any] = {}
        if isinstance(extra_ctk, dict):
            chat_template_kwargs.update(extra_ctk)
        if isinstance(body_ctk, dict):
            chat_template_kwargs.update(body_ctk)

        def _req_opt(key: str, default: Any = None) -> Any:
            if body.get(key) is not None:
                return body[key]
            if extra.get(key) is not None:
                return extra[key]
            if chat_template_kwargs.get(key) is not None:
                return chat_template_kwargs[key]
            return default

        logprobs = _req_opt("logprobs", False)
        top_logprobs = _req_opt("top_logprobs")
        if not isinstance(logprobs, bool):
            raise OpenAIAPIError(400, "logprobs must be a boolean.")
        if top_logprobs is not None and (not logprobs or type(top_logprobs) is not int or not 0 <= top_logprobs <= 20):
            raise OpenAIAPIError(400, "top_logprobs requires logprobs=true and an integer between 0 and 20.")
        span_config = _req_opt("constrained_spans")

        reasoning_obj = (
            body.get("reasoning")
            if isinstance(body.get("reasoning"), dict)
            else (extra.get("reasoning") if isinstance(extra.get("reasoning"), dict) else None)
        )
        enable_thinking = _req_opt("enable_thinking")
        reasoning_effort = _req_opt("reasoning_effort")
        preserve_thinking = _req_opt("preserve_thinking", True)
        raw_continue_final = _req_opt("continue_final_message")
        if raw_continue_final is None:
            continue_final_message = False
        elif isinstance(raw_continue_final, bool):
            continue_final_message = raw_continue_final
        else:
            raise OpenAIAPIError(400, "'continue_final_message' must be a boolean.")

        raw_prefill_thinking = _req_opt("prefill_thinking")
        if raw_prefill_thinking is not None and not isinstance(raw_prefill_thinking, str):
            raise OpenAIAPIError(400, "'prefill_thinking' must be a string.")
        prefill_thinking: Optional[str] = raw_prefill_thinking
        if continue_final_message and prefill_thinking is not None:
            raise OpenAIAPIError(
                400,
                "'continue_final_message' and 'prefill_thinking' are mutually exclusive.",
            )

        tool_call_grammar = bool(
            body.get("tool_call_grammar")
            if body.get("tool_call_grammar") is not None
            else extra.get("tool_call_grammar", False)
        )
        mtp_opt = body.get("mtp") if body.get("mtp") is not None else extra.get("mtp")
        raw_tmt = (
            body.get("thinking_max_tokens")
            if body.get("thinking_max_tokens") is not None
            else extra.get("thinking_max_tokens")
        )
        if raw_tmt is None and isinstance(reasoning_obj, dict) and reasoning_obj.get("max_tokens") is not None:
            raw_tmt = reasoning_obj.get("max_tokens")
        thinking_max_tokens: Optional[int] = None
        if raw_tmt is not None:
            tmt_val = int(raw_tmt)
            if tmt_val > 0:
                thinking_max_tokens = min(tmt_val, self.manager.max_seq_len)
        tools = body.get("tools")
        tool_choice = body.get("tool_choice")

        if prefill_thinking is not None and reasoning_obj:
            # A budget cannot open a completed thinking block or change its cached system prefix.
            reasoning_obj = {k: v for k, v in reasoning_obj.items() if k != "max_tokens"}
        effort = resolve_effort(enable_thinking, reasoning_effort, reasoning_obj)
        parse_tools, disallow_tool_call, forced_fn = _resolve_tool_choice(tools, tool_choice)
        param_schemas = build_tool_param_schemas(tools)
        prompt_text, images, opens_thinking, assistant_prefill = build_chat_prompt(
            messages,
            effort=effort,
            tools=tools,
            preserve_thinking=bool(preserve_thinking),
            forced_function_name=forced_fn,
            allow_remote_images=self.manager.allow_remote_images,
            continue_final_message=continue_final_message,
            prefill_thinking=prefill_thinking,
        )
        # When prefill_thinking is used (or continue_final_message already closed </think> or
        # continued mid-prose), the parser starts strictly post-thinking and must not enter
        # thinking mode on generated tokens.
        if prefill_thinking is not None:
            parse_thinking = False
        elif continue_final_message and not opens_thinking:
            parse_thinking = prompt_text.endswith("<|im_start|>assistant\n")
        else:
            parse_thinking = True
        root_prefix_text = compute_root_prefix_text(
            messages,
            effort=effort,
            tools=tools,
            allow_remote_images=self.manager.allow_remote_images,
        )

        max_tokens_raw = body.get("max_completion_tokens") or body.get("max_tokens") or 512
        max_tokens = int(max_tokens_raw)
        if max_tokens < 1 or max_tokens > self.manager.max_seq_len:
            raise OpenAIAPIError(400, f"max_tokens must be between 1 and {self.manager.max_seq_len}.")

        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", extra.get("top_k", 50)))
        min_p = float(body.get("min_p", extra.get("min_p", 0.0)))
        repetition_penalty = float(body.get("repetition_penalty", extra.get("repetition_penalty", 1.0)))
        presence_penalty = float(body.get("presence_penalty", extra.get("presence_penalty", 0.0)))
        seed = int(body["seed"]) if body.get("seed") is not None else random.randint(0, 2**31 - 1)
        stop_seqs = _parse_stop_seqs(body.get("stop"))
        stream = bool(body.get("stream", False))
        requested_model = body.get("model")
        trace_ctx = self._build_trace_ctx(body, extra)

        comp_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        gen_kwargs = dict(
            requested_model=requested_model,
            prompt_text=prompt_text,
            images=images,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            stop_seqs=stop_seqs,
            started_in_thinking=opens_thinking,
            parse_thinking=parse_thinking,
            parse_tools=parse_tools,
            param_schemas=param_schemas,
            disallow_tool_call=disallow_tool_call,
            assistant_prefill=assistant_prefill,
            root_prefix_text=root_prefix_text,
            tool_call_grammar=tool_call_grammar,
            mtp_opt=mtp_opt,
            thinking_max_tokens=thinking_max_tokens,
            trace_ctx=trace_ctx,
        )

        if logprobs:
            gen_kwargs["top_logprobs"] = top_logprobs or 0
        if span_config is not None:
            gen_kwargs["constrained_spans"] = _ConstrainedSpans(span_config, opens_thinking)

        if not stream:
            cfut = self.manager.submit_request(**gen_kwargs)
            model_id, res = await asyncio.wrap_future(cfut)

            message: dict[str, Any] = {
                "role": "assistant",
                "content": res["content"] if (res["content"] or not res["tool_calls"]) else None,
            }
            if res["reasoning_content"]:
                message["reasoning_content"] = res["reasoning_content"]
            if res["tool_calls"]:
                message["tool_calls"] = res["tool_calls"]

            return web.json_response(
                {
                    "id": comp_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": requested_model or model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "logprobs": res.get("logprobs"),
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": res["usage"],
                    "timings": res["timings"],
                    **({"constraint_telemetry": res["constraint_telemetry"]} if span_config is not None else {}),
                }
            )

        # True token-by-token SSE streaming (concurrent-batching enabled)
        stream_options = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
        include_usage = bool(stream_options.get("include_usage", True))

        # Validate model path up front before starting SSE headers so 404/400 return JSON errors
        resolved_model_id, _ = self.manager.resolve_model_path(requested_model)
        response_model = requested_model or resolved_model_id

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_ev = threading.Event()

        def on_event(kind: str, payload: Any) -> None:
            loop.call_soon_threadsafe(q.put_nowait, (kind, payload))

        async def write_sse(obj: Any) -> None:
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n" if not isinstance(obj, str) else obj
            await resp.write(line.encode("utf-8"))

        cfut = self.manager.submit_request(
            **gen_kwargs,
            on_event=on_event,
            cancel_event=cancel_ev,
        )

        def _on_done(f: concurrent.futures.Future) -> None:
            exc = f.exception()
            if exc is not None:
                loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))
            else:
                _, res_payload = f.result()
                loop.call_soon_threadsafe(q.put_nowait, ("done", res_payload))

        cfut.add_done_callback(_on_done)
        try:
            await write_sse(
                {
                    "id": comp_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": response_model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
                }
            )
            while True:
                kind, payload = await q.get()
                if kind == "reasoning_content":
                    await write_sse(
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": response_model,
                            "choices": [
                                {"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}
                            ],
                        }
                    )
                elif kind in ("content", "content_logprobs"):
                    choice = {"index": 0, "finish_reason": None}
                    if kind == "content_logprobs":
                        payload, choice["logprobs"] = payload
                    choice["delta"] = {"content": payload}
                    await write_sse(
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": response_model,
                            "choices": [choice],
                        }
                    )
                elif kind == "tool_call":
                    await write_sse(
                        {
                            "id": comp_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": response_model,
                            "choices": [
                                {"index": 0, "delta": {"tool_calls": [payload]}, "finish_reason": None}
                            ],
                        }
                    )
                elif kind == "done":
                    res = payload
                    end_chunk: dict[str, Any] = {
                        "id": comp_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": response_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                    }
                    if span_config is not None:
                        end_chunk["constraint_telemetry"] = res["constraint_telemetry"]
                    if include_usage:
                        end_chunk["usage"] = res["usage"]
                        end_chunk["timings"] = res["timings"]
                    await write_sse(end_chunk)
                    await write_sse("data: [DONE]\n\n")
                    break
                elif kind == "error":
                    await write_sse({"error": {"message": payload, "type": "server_error"}})
                    await write_sse("data: [DONE]\n\n")
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            cancel_ev.set()
        finally:
            cancel_ev.set()
            with contextlib.suppress(Exception):
                await asyncio.wrap_future(cfut)

        with contextlib.suppress(Exception):
            await resp.write_eof()
        return resp

    async def _handle_completions(self, request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        prompt_raw = body.get("prompt")
        if isinstance(prompt_raw, str):
            prompt_text = prompt_raw
        elif isinstance(prompt_raw, list) and prompt_raw and isinstance(prompt_raw[0], str):
            prompt_text = prompt_raw[0]
        else:
            raise OpenAIAPIError(400, "'prompt' must be a non-empty string or list of strings.")

        extra = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}
        max_tokens = int(body.get("max_tokens", 256))
        if max_tokens < 1 or max_tokens > self.manager.max_seq_len:
            raise OpenAIAPIError(400, f"max_tokens must be between 1 and {self.manager.max_seq_len}.")

        temperature = float(body.get("temperature", 0.7))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", extra.get("top_k", 50)))
        min_p = float(body.get("min_p", extra.get("min_p", 0.0)))
        repetition_penalty = float(body.get("repetition_penalty", extra.get("repetition_penalty", 1.0)))
        presence_penalty = float(body.get("presence_penalty", extra.get("presence_penalty", 0.0)))
        seed = int(body["seed"]) if body.get("seed") is not None else random.randint(0, 2**31 - 1)
        stop_seqs = _parse_stop_seqs(body.get("stop"))
        stream = bool(body.get("stream", False))
        requested_model = body.get("model")
        trace_ctx = self._build_trace_ctx(body, extra)

        comp_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        gen_kwargs = dict(
            requested_model=requested_model,
            prompt_text=prompt_text,
            images=[],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            seed=seed,
            stop_seqs=stop_seqs,
            started_in_thinking=False,
            parse_thinking=False,
            parse_tools=False,
            param_schemas={},
            trace_ctx=trace_ctx,
        )

        if not stream:
            cfut = self.manager.submit_request(**gen_kwargs)
            model_id, res = await asyncio.wrap_future(cfut)
            return web.json_response(
                {
                    "id": comp_id,
                    "object": "text_completion",
                    "created": created,
                    "model": requested_model or model_id,
                    "choices": [
                        {
                            "index": 0,
                            "text": res["content"],
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": res["usage"],
                    "timings": res["timings"],
                }
            )

        resolved_model_id, _ = self.manager.resolve_model_path(requested_model)
        response_model = requested_model or resolved_model_id

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream",
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        cancel_ev = threading.Event()

        def on_event(_kind: str, delta: Any) -> None:
            loop.call_soon_threadsafe(q.put_nowait, ("delta", str(delta)))

        async def write_sse(obj: Any) -> None:
            line = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n" if not isinstance(obj, str) else obj
            await resp.write(line.encode("utf-8"))

        cfut = self.manager.submit_request(
            **gen_kwargs,
            on_event=on_event,
            cancel_event=cancel_ev,
        )

        def _on_done(f: concurrent.futures.Future) -> None:
            exc = f.exception()
            if exc is not None:
                loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))
            else:
                _, res_payload = f.result()
                loop.call_soon_threadsafe(q.put_nowait, ("done", res_payload))

        cfut.add_done_callback(_on_done)
        try:
            while True:
                kind, payload = await q.get()
                if kind == "delta":
                    await write_sse(
                        {
                            "id": comp_id,
                            "object": "text_completion",
                            "created": created,
                            "model": response_model,
                            "choices": [{"index": 0, "text": payload, "finish_reason": None}],
                        }
                    )
                elif kind == "done":
                    res = payload
                    await write_sse(
                        {
                            "id": comp_id,
                            "object": "text_completion",
                            "created": created,
                            "model": response_model,
                            "choices": [{"index": 0, "text": "", "finish_reason": res["finish_reason"]}],
                            "usage": res["usage"],
                            "timings": res["timings"],
                        }
                    )
                    await write_sse("data: [DONE]\n\n")
                    break
                elif kind == "error":
                    await write_sse({"error": {"message": payload, "type": "server_error"}})
                    await write_sse("data: [DONE]\n\n")
                    break
        except (ConnectionResetError, asyncio.CancelledError):
            cancel_ev.set()
        finally:
            cancel_ev.set()
            with contextlib.suppress(Exception):
                await asyncio.wrap_future(cfut)

        with contextlib.suppress(Exception):
            await resp.write_eof()
        return resp
