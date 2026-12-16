"""Native ComfyUI OpenAI-compatible LLM/VLM API routes (opt-in via ``--enable-openai-api``).

Exposes:
- ``GET  /v1/models``
- ``POST /v1/chat/completions`` (text, ``image_url``, ``tools``/``tool_calls``/``tool_choice``,
  ``<think>`` reasoning separation, pinned root + multi-turn ``HybridPrefixCache``, SSE streaming)
- ``POST /v1/completions`` (streaming and non-streaming raw completions)

Integrates directly with ComfyUI's ``model_management`` lifecycle:
- Loads checkpoints through ``comfy.sd.load_clip`` (``ModelPatcher``).
- Serializes GPU access with active ComfyUI workflow execution.
- Registers a ``model_management.free_memory`` eviction hook that immediately clears in-VRAM
  prefix caches, vision embedding caches, and captured CUDA Graphs whenever ComfyUI reclaims
  VRAM for downstream diffusion/video models.
- Provides an opt-in NVTX + ``cudaProfilerApi`` hot-trace hook (``extra_body: {"nvtx_trace": true}``)
  for deterministic steady-state profiling with Nsight Systems.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import contextlib
import hashlib
import hmac
import io
import ipaddress
import json
import logging
import os
import random
import re
import socket
import threading
import time
import urllib.parse
import urllib.request
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import torch
from aiohttp import web
from PIL import Image

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
import comfy.sd
import folder_paths
from comfy.cli_args import args
from comfy.text_encoders import qwen_vl
from comfy.text_encoders.llama import (
    FixedKVCache,
    KVCacheModel,
    generate_dtype,
    penalty_active,
    validate_repetition_penalty,
)
from comfy.text_encoders.qwen4 import (
    PLEState,
    QSAKVCache,
    Qwen4,
    Qwen4LinearKV,
    VALID_REASONING_EFFORTS,
    attach_qwen4_execution_counters,
)

logger = logging.getLogger(__name__)

PREFILL_CHUNK_SIZE = 2048
VISION_CACHE_SLOTS = 24
MAX_IMAGE_BYTES = 25 * 1024 * 1024
DEFAULT_ROOT_PREFIX_SLOTS = 4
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
        if enable_thinking is None and reasoning_effort is None and reasoning_obj.get("max_tokens"):
            mt = int(reasoning_obj["max_tokens"])
            enable_thinking = mt > 0
            if mt > 0:
                reasoning_effort = "low" if mt <= 1600 else "high"

    if reasoning_effort is not None and reasoning_effort != "default":
        eff = str(reasoning_effort).strip().lower()
        if eff in ("none", "false", "disabled"):
            eff = "off"
        elif eff == "medium":
            eff = "high"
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
) -> tuple[str, list[LoadedImage], bool, str]:
    """Render official Qwen4 append-only chat template.

    Keeping ``# Tools`` in the initial system block guarantees append-only prefix stability
    even when ``tool_choice`` switches to ``"none"`` mid-conversation.
    """
    ordered = _reorder_tool_messages(messages)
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

    for i, msg in enumerate(ordered):
        raw_role = str(msg.get("role", "user")).lower()
        role = "system" if raw_role == "developer" else raw_role

        if role in ("system", "user"):
            body = _render_content_and_collect_images(
                msg.get("content"), images, allow_remote_images=allow_remote_images
            )
            chunks.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        elif role == "assistant":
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
                        events.append(("content", f"<tool_call>{self.tool_buf}"))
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
                        events.append(("reasoning_content" if self.in_thinking else "content", emit))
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
                        events.append(("reasoning_content" if self.in_thinking else "content", emit))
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
                        events.append(("content", f"<tool_call>{self.tool_buf}</tool_call>"))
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
                        events.append(("content", f"<tool_call>{self.tool_buf}"))
                    self.tool_buf = ""
                    self.in_tool_call = False
                elif emit:
                    events.append(("reasoning_content" if self.in_thinking else "content", emit))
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
                    events.append(("reasoning_content" if self.in_thinking else "content", emit))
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

    def __init__(self, max_slots: int = 8, max_root_slots: int = DEFAULT_ROOT_PREFIX_SLOTS) -> None:
        self.max_slots = max(0, int(max_slots))
        self.max_root_slots = max(1, int(max_root_slots)) if self.max_slots > 0 else 0
        self._entries: OrderedDict[tuple[Any, ...], HybridPrefixSnapshot] = OrderedDict()
        self._root_entries: OrderedDict[tuple[Any, ...], HybridPrefixSnapshot] = OrderedDict()
        self.hits = 0
        self.root_hits = 0
        self.misses = 0

    def clear(self) -> int:
        count = len(self._entries) + len(self._root_entries)
        self._entries.clear()
        self._root_entries.clear()
        return count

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
    def _clone_qsa_state(kv: QSAKVCache, slen: int) -> tuple[Any, ...]:
        k_slice = kv.key[:, :, :slen].detach().clone()
        v_slice = kv.value[:, :, :slen].detach().clone()
        k_raw_s = kv.k_raw[:, :slen].detach().clone() if kv.k_raw is not None else None
        pos_raw_s = kv.pos_raw[:, :slen].detach().clone() if kv.pos_raw is not None else None
        n_pools = slen // kv.compress_ratio if (kv.k_pool is not None and kv.compress_ratio > 1) else 0
        k_pool_s = kv.k_pool[:, :n_pools].detach().clone() if (kv.k_pool is not None and n_pools > 0) else None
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

        layer_states: list[Any] = []
        for kv in kv_model.caches:
            if isinstance(kv, Qwen4LinearKV):
                layer_states.append(
                    ("gdn", kv.conv_state.detach().clone(), kv.recurrent_state.detach().clone())
                )
            elif isinstance(kv, QSAKVCache):
                layer_states.append(self._clone_qsa_state(kv, seq_len))
            elif isinstance(kv, FixedKVCache):
                layer_states.append(
                    ("fixed_kv", kv.key[:, :, :seq_len].detach().clone(), kv.value[:, :, :seq_len].detach().clone())
                )
            else:
                return

        ple_snap: Optional[tuple[torch.Tensor, list[int]]] = None
        if getattr(kv_model, "extra_caches", None):
            ple = kv_model.extra_caches[0]
            if isinstance(ple, PLEState):
                ple_snap = (ple.conv_state.detach().clone(), list(ple.token_history))

        mtp_snap: Optional[tuple[Any, torch.Tensor]] = None
        if mtp_kv is not None and last_res_hc is not None and seq_len >= 1:
            mtp_snap = (
                self._clone_qsa_state(mtp_kv, max(0, seq_len - 1)),
                last_res_hc.detach().clone(),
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
        while len(pool) > cap:
            pool.popitem(last=False)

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
            restored_last_hc = saved_hc.clone()
        return slen, restored_last_hc

    def stats(self) -> dict[str, Any]:
        return {
            "slots_used": len(self._entries),
            "max_slots": self.max_slots,
            "root_slots_used": len(self._root_entries),
            "max_root_slots": self.max_root_slots,
            "hits": self.hits,
            "root_hits": self.root_hits,
            "misses": self.misses,
            "cached_lengths": [s.seq_len for s in self._entries.values()],
            "root_cached_lengths": [s.seq_len for s in self._root_entries.values()],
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


class OpenAIModelManager:
    """Manages ComfyUI text-encoder loading, prefix/vision caching, and VRAM lifecycle hooks."""

    def __init__(
        self,
        *,
        prompt_server: Any = None,
        default_model: Optional[str] = None,
        max_seq_len: int = 28672,
        prefix_cache_slots: int = 8,
        allow_remote_images: Optional[bool] = None,
        workflow_wait_timeout_s: float = WORKFLOW_WAIT_TIMEOUT_S,
    ) -> None:
        self.prompt_server = prompt_server
        self.default_model = default_model
        self.max_seq_len = max(64, int(max_seq_len))
        self.prefix_cache = HybridPrefixCache(max_slots=prefix_cache_slots)
        self.vision_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        if allow_remote_images is None:
            allow_remote_images = os.environ.get("COMFY_OPENAI_ALLOW_REMOTE_IMAGES", "").strip().lower() in (
                "1",
                "true",
                "yes",
            )
        self.allow_remote_images = bool(allow_remote_images)
        self.workflow_wait_timeout_s = float(workflow_wait_timeout_s)

        self._lock = asyncio.Lock()
        self._state_lock = threading.RLock()
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="comfy-openai")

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
        self._decode_skip_ids: frozenset[int] = frozenset()
        self._grammar_vocab: Optional[GrammarVocabIndex] = None
        self._eviction_count: int = 0
        self._loading_self: bool = False
        self._callback_registered: bool = False

        comfy.model_management.register_memory_free_callback(self._on_memory_free)
        self._callback_registered = True

    def close(self) -> None:
        if self._callback_registered:
            comfy.model_management.unregister_memory_free_callback(self._on_memory_free)
            self._callback_registered = False
        self.evict_vram_caches()
        self._executor.shutdown(wait=False)

    def _on_memory_free(self, device: Any, memory_required: float, keep_loaded: Any) -> int:
        """ComfyUI ``model_management.free_memory()`` callback.

        Immediately releases OpenAI VRAM prefix caches, ViT embedding caches, and captured
        Qwen4 CUDA Graphs whenever ComfyUI reclaims memory for another workflow/model.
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

    def evict_vram_caches(self, *, device: Any = None) -> int:
        """Evict in-VRAM prefix snapshots, ViT embeddings, and reset Qwen4 CUDA Graphs."""
        with self._state_lock:
            evicted = self.prefix_cache.clear()
            evicted += len(self.vision_cache)
            self.vision_cache.clear()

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
            self.evict_vram_caches()
            clip_model, transformer, hf_tok = _extract_transformer_and_tokenizer(clip)
            self._clip = clip
            self._clip_model = clip_model
            self._transformer = transformer
            self._hf_tokenizer = hf_tok
            self._loaded_model_id = model_id
            self._loaded_ckpt_path = ckpt_path
            self._grammar_vocab = None
            self._counters = attach_qwen4_execution_counters(transformer) if _is_qwen4_transformer(transformer) else None

            stop_ids: set[int] = set()
            cfg = getattr(getattr(transformer, "model", None), "config", None)
            if cfg is not None and getattr(cfg, "stop_tokens", None):
                stop_ids.update(int(x) for x in cfg.stop_tokens)

            self._tool_call_token_id = None
            self._close_tool_call_token_id = None
            self._decode_skip_ids = frozenset()
            if hf_tok is not None and hasattr(hf_tok, "get_vocab"):
                vocab = hf_tok.get_vocab()
                self._tool_call_token_id = vocab.get("<tool_call>")
                self._close_tool_call_token_id = vocab.get("</tool_call>")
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
                clip = comfy.sd.load_clip(
                    ckpt_paths=[ckpt_path],
                    embedding_directory=folder_paths.get_folder_paths("embeddings"),
                    clip_type=clip_type,
                )
                self.attach_loaded_clip(model_id, clip, ckpt_path=ckpt_path)
                logger.info("OpenAI API loaded %s in %.2fs", model_id, time.perf_counter() - t0)

            clip = self._clip
            patcher = getattr(clip, "patcher", None)
            if patcher is not None:
                already_loaded = False
                for loaded in comfy.model_management.current_loaded_models:
                    if loaded.model is patcher and loaded.model_offloaded_memory() == 0:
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

    async def wait_for_comfy_idle(self) -> None:
        """Wait cooperatively while a ComfyUI workflow is actively running on the GPU."""
        ps = self.prompt_server
        if ps is None or not hasattr(ps, "prompt_queue"):
            return
        deadline = time.monotonic() + max(0.0, self.workflow_wait_timeout_s)
        while True:
            running, _ = ps.prompt_queue.get_current_queue_volatile()
            if not running:
                return
            if time.monotonic() >= deadline:
                raise OpenAIAPIError(
                    503,
                    "ComfyUI is currently executing a workflow on the GPU. Please retry shortly.",
                    err_type="server_error",
                    code="server_busy",
                )
            await asyncio.sleep(WORKFLOW_POLL_INTERVAL_S)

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
        if cached is not None and cached[0].device == device:
            self.vision_cache.move_to_end(loaded_img.sha256)
            return cached
        vis_emb, grid = self._transformer.preprocess_embed(
            {"type": "image", "data": loaded_img.tensor, "original_type": "image"},
            device,
        )
        pair = (vis_emb.detach().to(device, dtype=exec_dtype), grid.detach().to(device))
        self.vision_cache[loaded_img.sha256] = pair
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
            try:
                emb = self._transformer.model.embed_tokens(ids_t, out_dtype=exec_dtype)
            except TypeError:
                emb = self._transformer.model.embed_tokens(ids_t).to(exec_dtype)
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
        trace_ctx: Optional[HotTraceContext] = None,
    ) -> dict[str, Any]:
        if self._counters is not None:
            self._counters.reset()
        comfy.model_management.interrupt_current_processing(False)

        t0 = time.perf_counter()
        qwen4 = self._transformer
        patcher = getattr(self._clip, "patcher", None)
        device = (
            patcher.load_device
            if patcher is not None and getattr(patcher, "load_device", None) is not None
            else next(qwen4.parameters()).device
        )
        exec_dtype = generate_dtype(device) if device.type == "cuda" else next(qwen4.parameters()).dtype
        if trace_ctx is None:
            trace_ctx = HotTraceContext(enabled=False, device=device)
        else:
            trace_ctx.bind_device(device)

        # Keep captured graphs alive across consecutive OpenAI turns; free_memory() hook resets immediately on pressure.
        if hasattr(qwen4, "persist_cuda_graphs"):
            qwen4.persist_cuda_graphs = True
        if hasattr(qwen4.model, "persist_cuda_graphs"):
            qwen4.model.persist_cuda_graphs = True

        with trace_ctx.range("openai.request"), torch.inference_mode(), comfy.model_management.cuda_device_context(device), comfy.ops.use_quantized_matmul(self._clip.cond_stage_model, device):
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
            past_key_values = cache.caches
            ple_state = cache.extra_caches[0] if (cfg.ple_layer_idx >= 0 and cache.extra_caches) else None

            # Optional MTP KV cache when running on a build with MTP head attached
            mtp_kv = None
            mtp_loaded = getattr(qwen4, "mtp", None) is not None and hasattr(qwen4, "_borrow_mtp_kv_cache")
            if mtp_loaded and mtp_opt not in (False, "off", "0", 0):
                mtp_kv = qwen4._borrow_mtp_kv_cache(1, self.max_seq_len, device, exec_dtype)

            # Prefix cache lookup (session + pinned root pools)
            snap = self.prefix_cache.lookup(prompt_keys) if self.prefix_cache.max_slots > 0 else None
            cached_tokens = 0
            restored_last_hc = None
            if snap is not None and snap.seq_len < prompt_tokens:
                with trace_ctx.range("openai.prefix_restore"):
                    cached_tokens, restored_last_hc = self.prefix_cache.restore_into(
                        snap, cache, mtp_kv=mtp_kv
                    )

            rep_pen = validate_repetition_penalty(repetition_penalty)
            penalize = penalty_active(rep_pen, presence_penalty)
            do_sample = temperature > 1e-6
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

            # Chunked prefill of uncached suffix [cached_tokens : prompt_tokens]
            x_last: Optional[torch.Tensor] = None
            prev_res_hc_last = restored_last_hc
            c0 = cached_tokens
            chunk_idx = 0
            with trace_ctx.range("openai.prefill"):
                while c0 < prompt_tokens:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    c1 = min(prompt_tokens, c0 + PREFILL_CHUNK_SIZE)
                    if need_root_snap and c0 < root_prefix_len < c1:
                        c1 = root_prefix_len
                    chunk_embeds = embeds[:, c0:c1, :]
                    chunk_pos = self._slice_pos_ids(position_ids, c0, c1)
                    chunk_ids = initial_input_ids[:, c0:c1] if initial_input_ids is not None else None
                    with trace_ctx.range(f"openai.prefill_chunk_{chunk_idx}"):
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
                    chunk_idx += 1
                    if need_root_snap and c0 == root_prefix_len:
                        self.prefix_cache.save(
                            prompt_keys[:root_prefix_len],
                            cache,
                            is_root=True,
                            mtp_kv=mtp_kv if prev_res_hc_last is not None else None,
                            last_res_hc=prev_res_hc_last,
                        )
                        need_root_snap = False

            # Snapshot A: Post-prefill state
            if save_to_prefix_cache and self.prefix_cache.max_slots > 0 and prompt_tokens >= 8 and x_last is not None:
                self.prefix_cache.save(prompt_keys, cache)

            next_pos = int(position_ids[..., -1].max()) + 1
            del embeds, position_ids

            generated_token_ids: list[int] = []
            committed_token_ids: list[int] = []
            t_first: Optional[float] = None
            interrupted_by_stop = False
            interrupted_by_client = False

            if x_last is None:
                interrupted_by_client = True
            else:
                with trace_ctx.range("openai.first_token"):
                    logits = qwen4.logits(x_last)[:, -1]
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
                    if grammar_fsm is not None:
                        grammar_fsm.on_token(token_id)
                    t_first = time.perf_counter()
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
                whole_graph_kv_cap = self.max_seq_len
                pending_graph_out: Optional[tuple[torch.Tensor, torch.Tensor]] = None

                def _exit_whole_graph_stack() -> None:
                    nonlocal whole_graph_stack, whole_graph_sig, pending_graph_out
                    if pending_graph_out is not None and device.type == "cuda":
                        torch.cuda.current_stream(device).synchronize()
                        pending_graph_out = None
                    if whole_graph_stack is not None:
                        whole_graph_stack.close()
                        whole_graph_stack = None
                    whole_graph_sig = None

                if (
                    not interrupted_by_stop
                    and token_id not in self._stop_token_ids
                    and eff_max_tokens > 1
                ):
                    if (
                        device.type == "cuda"
                        and exec_dtype == torch.bfloat16
                        and not comfy.model_management.args.disable_cuda_graphs
                        and getattr(qwen4.model, "enable_block_cuda_graphs", False)
                        and getattr(qwen4.model, "enable_whole_model_cuda_graph", False)
                    ):
                        stack = contextlib.ExitStack()
                        try:
                            for kv_item in past_key_values:
                                stack.enter_context(kv_item.cast(device))
                            if ple_state is not None:
                                stack.enter_context(ple_state.cast(device))
                            sig = qwen4.model._validate_whole_model_graph_eligibility(
                                device, exec_dtype, past_key_values, ple_state, has_padding_mask=False
                            )
                        except Exception:
                            stack.close()
                            sig = None
                        if sig is not None:
                            whole_graph_stack = stack
                            whole_graph_sig = sig
                            whole_graph_kv_cap = int(sig[4]) if int(sig[4]) > 0 else self.max_seq_len
                        else:
                            stack.close()

                    max_graph_past = min(whole_graph_kv_cap, indexer_dense_limit)
                    try:
                        with trace_ctx.hot_decode_window():
                            for step in range(1, eff_max_tokens):
                                if cancel_event is not None and cancel_event.is_set():
                                    interrupted_by_client = True
                                    break
                                past_len = int(past_key_values[0].index)
                                with trace_ctx.range(f"openai.decode_step_{step}"):
                                    if pending_graph_out is not None or (
                                        whole_graph_sig is not None
                                        and past_len > 0
                                        and past_len < max_graph_past
                                    ):
                                        if pending_graph_out is not None:
                                            static_logits, static_next_tok = pending_graph_out
                                            pending_graph_out = None
                                        else:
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
                                            )
                                            for kv_item in past_key_values:
                                                kv_item.advance(1)
                                            if ple_state is not None:
                                                ple_state.advance(1)
                                            committed_token_ids.append(last_host_token_id)

                                        grammar_active = grammar_fsm is not None and grammar_fsm.active
                                        if (
                                            (not do_sample or temperature <= 1e-6)
                                            and not penalize
                                            and mask_tool_id is None
                                            and not grammar_active
                                        ):
                                            token_id = int(static_next_tok[0, 0].item())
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

                                        # Pipeline next step's captured graph before host decode/SSE flush
                                        next_step_past = int(past_key_values[0].index)
                                        if (
                                            token_id not in self._stop_token_ids
                                            and (step + 1) < eff_max_tokens
                                            and whole_graph_sig is not None
                                            and qwen4.model._whole_graph is not None
                                            and next_step_past < max_graph_past
                                            and (cancel_event is None or not cancel_event.is_set())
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
                                            )
                                            for kv_item in past_key_values:
                                                kv_item.advance(1)
                                            if ple_state is not None:
                                                ple_state.advance(1)
                                            committed_token_ids.append(token_id)
                                    else:
                                        _exit_whole_graph_stack()
                                        decode_tokens.fill_(last_host_token_id)
                                        try:
                                            step_embeds = qwen4.model.embed_tokens(decode_tokens, out_dtype=exec_dtype)
                                        except TypeError:
                                            step_embeds = qwen4.model.embed_tokens(decode_tokens).to(exec_dtype)
                                        step_pos_ids = torch.tensor([[next_pos]], device=device)
                                        x_step, _, past_key_values = qwen4.model.forward(
                                            None,
                                            embeds=step_embeds,
                                            attention_mask=None,
                                            past_key_values=past_key_values,
                                            position_ids=step_pos_ids,
                                            input_ids=decode_tokens if cfg.ple_layer_idx >= 0 else None,
                                            ple_state=ple_state,
                                            host_token_id=last_host_token_id,
                                        )
                                        committed_token_ids.append(last_host_token_id)
                                        step_logits = qwen4.logits(x_step)[:, -1]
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
                                        del next_tok, step_logits, x_step, step_embeds, step_pos_ids

                                last_host_token_id = token_id
                                next_pos += 1
                                generated_token_ids.append(token_id)

                                if token_id in self._stop_token_ids:
                                    break

                                if on_event is not None or stop_seqs:
                                    decoded = (assistant_prefill + self._decode_ids(generated_token_ids)).rstrip("\ufffd")
                                    evs = parser.feed(decoded, final=False)
                                    if on_event is not None:
                                        for kind, payload in evs:
                                            on_event(kind, payload)
                                    if parser.stopped:
                                        interrupted_by_stop = True
                                        break
                    finally:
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
                        self.prefix_cache.save(full_keys, cache)

        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end

        hit_eos = bool(generated_token_ids and generated_token_ids[-1] in self._stop_token_ids)
        clean_ids = [t for t in generated_token_ids if t not in self._stop_token_ids]
        full_decoded = assistant_prefill + self._decode_ids(clean_ids)

        if on_event is not None:
            evs = parser.feed(full_decoded, final=True)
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
        if tool_calls:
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

        return {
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
        )
        self._explicit_api_key = api_key
        self._trace_factory = trace_factory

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
        if not self._effective_api_key() and _listen_has_non_loopback(getattr(args, "listen", "127.0.0.1")):
            logger.warning(
                "[OpenAI API] --enable-openai-api is active on non-loopback --listen=%s without "
                "--openai-api-key or COMFY_OPENAI_API_KEY. Set an API key before exposing this server.",
                getattr(args, "listen", ""),
            )

        routes = web.RouteTableDef()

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
        logger.info("OpenAI-compatible API routes registered: /v1/models, /v1/chat/completions, /v1/completions")

    async def _handle_chat_completions(self, request: web.Request, body: dict[str, Any]) -> web.StreamResponse:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise OpenAIAPIError(400, "'messages' must be a non-empty list.")

        extra = body.get("extra_body") if isinstance(body.get("extra_body"), dict) else {}
        reasoning_obj = (
            body.get("reasoning")
            if isinstance(body.get("reasoning"), dict)
            else (extra.get("reasoning") if isinstance(extra.get("reasoning"), dict) else None)
        )
        enable_thinking = (
            body.get("enable_thinking")
            if body.get("enable_thinking") is not None
            else extra.get("enable_thinking")
        )
        reasoning_effort = (
            body.get("reasoning_effort")
            if body.get("reasoning_effort") is not None
            else extra.get("reasoning_effort")
        )
        preserve_thinking = (
            body.get("preserve_thinking")
            if body.get("preserve_thinking") is not None
            else extra.get("preserve_thinking", True)
        )
        tool_call_grammar = bool(
            body.get("tool_call_grammar")
            if body.get("tool_call_grammar") is not None
            else extra.get("tool_call_grammar", False)
        )
        mtp_opt = body.get("mtp") if body.get("mtp") is not None else extra.get("mtp")
        tools = body.get("tools")
        tool_choice = body.get("tool_choice")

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
        )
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
            parse_thinking=True,
            parse_tools=parse_tools,
            param_schemas=param_schemas,
            disallow_tool_call=disallow_tool_call,
            assistant_prefill=assistant_prefill,
            root_prefix_text=root_prefix_text,
            tool_call_grammar=tool_call_grammar,
            mtp_opt=mtp_opt,
            trace_ctx=trace_ctx,
        )

        if not stream:
            async with self.manager._lock:
                await self.manager.wait_for_comfy_idle()
                loop = asyncio.get_running_loop()
                model_id, res = await loop.run_in_executor(
                    self.manager._executor,
                    lambda: self.manager.run_generation_sync(**gen_kwargs),
                )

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
                            "finish_reason": res["finish_reason"],
                        }
                    ],
                    "usage": res["usage"],
                    "timings": res["timings"],
                }
            )

        # True token-by-token SSE streaming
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

        async with self.manager._lock:
            await self.manager.wait_for_comfy_idle()

            def _worker() -> None:
                try:
                    _, res = self.manager.run_generation_sync(
                        **gen_kwargs,
                        on_event=on_event,
                        cancel_event=cancel_ev,
                    )
                    loop.call_soon_threadsafe(q.put_nowait, ("done", res))
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))

            fut = loop.run_in_executor(self.manager._executor, _worker)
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
                    elif kind == "content":
                        await write_sse(
                            {
                                "id": comp_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": response_model,
                                "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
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
                await fut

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
            async with self.manager._lock:
                await self.manager.wait_for_comfy_idle()
                loop = asyncio.get_running_loop()
                model_id, res = await loop.run_in_executor(
                    self.manager._executor,
                    lambda: self.manager.run_generation_sync(**gen_kwargs),
                )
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

        async with self.manager._lock:
            await self.manager.wait_for_comfy_idle()

            def _worker() -> None:
                try:
                    _, res = self.manager.run_generation_sync(
                        **gen_kwargs,
                        on_event=on_event,
                        cancel_event=cancel_ev,
                    )
                    loop.call_soon_threadsafe(q.put_nowait, ("done", res))
                except Exception as exc:
                    loop.call_soon_threadsafe(q.put_nowait, ("error", str(exc)))

            fut = loop.run_in_executor(self.manager._executor, _worker)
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
                await fut

        with contextlib.suppress(Exception):
            await resp.write_eof()
        return resp
