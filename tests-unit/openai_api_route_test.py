"""Unit & integration tests for native ComfyUI OpenAI-compatible API routes (api_server/routes/openai.py).

Runs completely on CPU (no GPU required) using real tiny Qwen4 models, real aiohttp TestClient,
and real comfy.model_management.free_memory() lifecycle hooks.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from comfy.cli_args import args as cli_args

cli_args.cpu = True

import comfy.model_management as mm
import comfy.model_patcher as mp
import comfy.ops as comfy_ops
import folder_paths
import server
from api_server.routes.openai import (
    GrammarVocabIndex,
    HotTraceContext,
    OpenAIAPIError,
    OpenAIModelManager,
    OpenAIRoutes,
    ToolCallGrammarFSM,
    _ConstrainedSpans,
    _discover_mtp_sidecar,
    build_chat_prompt,
    build_tool_param_schemas,
    compute_root_prefix_text,
    extract_tool_calls,
    load_image_with_hash,
)
from comfy.text_encoders import qwen4 as qwen4_mod


# ---------------------------------------------------------------------------
# Deterministic Tiny Word-Level Tokenizer & Tiny Real CPU Qwen4 Fixture
# ---------------------------------------------------------------------------
class TinyHFTokenizer:
    """Minimal deterministic tokenizer supporting special tags (<think>, <tool_call>, <|im_end|>)."""

    SPECIAL_TOKENS = [
        "<pad>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|im_start|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        "<|vision_start|>",
        "<|image_pad|>",
        "<|vision_end|>",
    ]

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {}
        self._id2tok: dict[int, str] = {}
        for tok in self.SPECIAL_TOKENS:
            self._add(tok)
        self.all_special_ids = [self._tok2id[t] for t in self.SPECIAL_TOKENS]
        # Pre-seed common ASCII pieces so fixed output sequences decode cleanly
        for piece in (
            "Hello",
            " world",
            "!",
            "thinking",
            " step",
            " answer",
            "42",
            "\n",
            " ",
            "<function=get_weather>",
            "<parameter=city>",
            "Paris",
            "</parameter>",
            "<parameter=days>",
            "3",
            "<parameter=metric>",
            "true",
            "</function>",
            '{"name": "calc", "arguments": {"x": 7}}',
        ):
            self._add(piece)

    def _add(self, tok: str) -> int:
        if tok not in self._tok2id:
            tid = len(self._tok2id)
            self._tok2id[tok] = tid
            self._id2tok[tid] = tok
        return self._tok2id[tok]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok2id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        specials_sorted = sorted(self.SPECIAL_TOKENS, key=len, reverse=True)
        while i < n:
            matched = None
            for sp in specials_sorted:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self._tok2id[matched])
                i += len(matched)
                continue
            # Group short word/punct chunks up to 8 chars (keeping deterministic ids < 256)
            j = i + 1
            while j < n and j - i < 8 and text[j] not in " \n<>":
                j += 1
            chunk = text[i:j]
            if chunk in self._tok2id:
                ids.append(self._tok2id[chunk])
            else:
                # Hash deterministically into reserved printable range [64, 240)
                h = 64 + (sum(ord(c) * (idx + 1) for idx, c in enumerate(chunk)) % 176)
                self._id2tok.setdefault(h, chunk)
                ids.append(h)
            i = j
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        special_set = set(self.all_special_ids)
        for tid in ids:
            if skip_special_tokens and tid in special_set:
                continue
            out.append(self._id2tok.get(int(tid), ""))
        return "".join(out)

    def batch_decode(self, seqs: list[list[int]], skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]


class ScriptedQwen4(qwen4_mod.Qwen4):
    """Real tiny CPU Qwen4 whose ``logits()`` emits a scripted sequence of token IDs cleanly."""

    def __init__(self, config_dict: dict, scripted_ids: list[int], vocab_size: int = 256) -> None:
        super().__init__(
            config_dict,
            dtype=torch.float32,
            device=torch.device("cpu"),
            operations=comfy_ops.disable_weight_init,
        )
        with torch.no_grad():
            for mod in self.modules():
                if hasattr(mod, "in_features") and hasattr(mod, "out_features") and not hasattr(mod, "weight"):
                    w = torch.randn(mod.out_features, mod.in_features, dtype=torch.float32) * 0.02
                    mod.weight = torch.nn.Parameter(w, requires_grad=False)
            for p in self.parameters():
                if p.is_meta or not torch.isfinite(p).all():
                    p.data = torch.randn_like(p, device="cpu", dtype=torch.float32) * 0.02
                else:
                    p.normal_(0.0, 0.02)
        self._scripted_ids: list[int] = list(scripted_ids)
        self._emit_cursor: int = 0
        self._vocab_size = vocab_size
        self.prefill_call_lengths: list[int] = []
        self.invalidate_calls: int = 0

    def set_scripted_ids(self, ids: list[int]) -> None:
        self._scripted_ids = list(ids)
        self._emit_cursor = 0

    def prefill(self, embeds, past_key_values, position_ids=None, **kwargs):
        self.prefill_call_lengths.append(int(embeds.shape[1]))
        return super().prefill(embeds, past_key_values, position_ids=position_ids, **kwargs)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.full((x.shape[0], x.shape[1], self._vocab_size), -10.0, device=x.device, dtype=torch.float32)
        if self._emit_cursor < len(self._scripted_ids):
            tid = self._scripted_ids[self._emit_cursor]
            self._emit_cursor += 1
        else:
            tid = 1  # <|im_end|>
        out[:, -1, tid] = 20.0
        # Give a safe fallback token a secondary positive score so masking <tool_call> yields clean prose
        out[:, -1, self._vocab_size - 1] = 5.0
        return out

    def preprocess_embed(self, embed: dict, device: torch.device):
        # Deterministic 2-token visual embedding derived from image pixel mean
        img = embed["data"].to(device=device, dtype=torch.float32)
        val = float(img.mean().item())
        vis_emb = torch.full((1, 2, self.model.config.hidden_size), val, device=device, dtype=torch.float32)
        grid = torch.tensor([[1, 2, 2]], dtype=torch.long, device=device)
        return vis_emb, grid

    def invalidate_cuda_graphs(self) -> int:
        self.invalidate_calls += 1
        return super().invalidate_cuda_graphs() + 1


def _make_tiny_qwen4_config() -> dict:
    return {
        "vocab_size": 256,
        "hidden_size": 64,
        "hc_count": 4,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000.0,
        "mrope_section": [2, 1, 1],
        "indexer_n_heads": 0,
        "indexer_head_dim": 0,
        "indexer_compress_ratio": 0,
        "indexer_budget": 0,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "conv_kernel_size": 4,
        "num_experts": 0,
        "intermediate_size": 128,
        "ple_layer_idx": -1,
        "lm_head": True,
        "mtp": False,
        "has_vision": False,
        "stop_tokens": [1, 2],
    }


def _make_fake_qwen4_clip(scripted_pieces: list[str]) -> tuple[SimpleNamespace, ScriptedQwen4, TinyHFTokenizer]:
    tok = TinyHFTokenizer()
    vocab = tok.get_vocab()
    # Reserve last token id for clean fallback prose when <tool_call> is masked
    tok._id2tok[255] = "No tool used."
    scripted_ids = [vocab[p] for p in scripted_pieces] + [vocab["<|im_end|>"]]
    qwen4 = ScriptedQwen4(_make_tiny_qwen4_config(), scripted_ids=scripted_ids)

    class _FakeCondStage(torch.nn.Module):
        def __init__(self, tr):
            super().__init__()
            self.qwen4 = SimpleNamespace(transformer=tr)
            self._tr = tr

    cond_stage = _FakeCondStage(qwen4)
    patcher = mp.ModelPatcher(cond_stage, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    img_pad_id = vocab["<|image_pad|>"]

    def _tokenize(text: str, images=None, skip_template=False, min_length=1):
        ids = tok.encode(text)
        items = []
        img_idx = 0
        for tid in ids:
            if tid == img_pad_id and images and img_idx < len(images):
                items.append(({"type": "image", "data": images[img_idx]}, 1.0))
                img_idx += 1
            else:
                items.append((tid, 1.0))
        return {"qwen4": [items]}

    clip = SimpleNamespace(
        cond_stage_model=cond_stage,
        patcher=patcher,
        tokenizer=SimpleNamespace(qwen4=SimpleNamespace(tokenizer=tok)),
        tokenize=_tokenize,
        decode=lambda ids, skip_special_tokens=True: tok.decode(ids, skip_special_tokens=skip_special_tokens),
    )
    return clip, qwen4, tok


def _png_data_uri(rgb: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (8, 8), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# ---------------------------------------------------------------------------
# 1. CLI Flag Parsing & Route Gating
# ---------------------------------------------------------------------------
def _parse_cli_flags(*argv: str) -> list[str]:
    code = (
        "import comfy.options; comfy.options.enable_args_parsing(); from comfy.cli_args import args; "
        "print(args.enable_openai_api, args.openai_api_key, args.openai_default_model, "
        "args.openai_max_seq_len, args.openai_prefix_cache_slots, "
        "args.openai_mtp_path, args.openai_mtp_mode, args.openai_mtp_k, "
        "args.openai_max_batch_size, args.openai_batch_kv_cap)"
    )
    out = subprocess.run([sys.executable, "-c", code, *argv], capture_output=True, text=True, check=True)
    return out.stdout.split()[-10:]


def test_cli_flags_defaults_and_overrides():
    assert _parse_cli_flags() == ["False", "None", "None", "28672", "8", "None", "auto", "3", "16", "8192"]
    assert _parse_cli_flags(
        "--enable-openai-api",
        "--openai-api-key",
        "secret-key",
        "--openai-default-model",
        "qwen4.safetensors",
        "--openai-max-seq-len",
        "8192",
        "--openai-prefix-cache-slots",
        "4",
        "--openai-mtp-path",
        "qwen4_mtp.safetensors",
        "--openai-mtp-mode",
        "2",
        "--openai-mtp-k",
        "2",
        "--openai-max-batch-size",
        "8",
        "--openai-batch-kv-cap",
        "4096",
    ) == ["True", "secret-key", "qwen4.safetensors", "8192", "4", "qwen4_mtp.safetensors", "2", "2", "8", "4096"]


@pytest.mark.asyncio
async def test_route_gating_off_by_default_and_on_when_enabled(monkeypatch):
    # Disabled by default -> 0 /v1/* routes registered
    monkeypatch.setattr(cli_args, "enable_openai_api", False)
    ps_off = server.PromptServer(None, MagicMock(enabled=False))
    ps_off.add_routes()
    v1_paths_off = [
        r.resource.canonical
        for r in ps_off.app.router.routes()
        if hasattr(r.resource, "canonical") and r.resource.canonical.startswith("/v1/")
    ]
    assert v1_paths_off == []
    assert ps_off.openai_routes is None

    # Enabled -> /v1/health, /v1/models, /v1/chat/completions, /v1/completions registered
    monkeypatch.setattr(cli_args, "enable_openai_api", True)
    ps_on = server.PromptServer(None, MagicMock(enabled=False))
    ps_on.add_routes()
    try:
        v1_paths_on = {
            r.resource.canonical
            for r in ps_on.app.router.routes()
            if hasattr(r.resource, "canonical") and r.resource.canonical.startswith("/v1/")
        }
        assert v1_paths_on == {"/v1/health", "/v1/models", "/v1/chat/completions", "/v1/completions"}
    finally:
        ps_on.openai_routes.manager.close()


# ---------------------------------------------------------------------------
# 2. Bearer Auth (hmac.compare_digest)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bearer_auth_enforced_and_env_fallback(monkeypatch):
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda folder: ["demo_llm.safetensors"])
    manager = OpenAIModelManager(prefix_cache_slots=4)
    routes = OpenAIRoutes(manager=manager, api_key="sk-test-token-123")
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            r_missing = await client.get("/v1/models")
            assert r_missing.status == 401
            body = await r_missing.json()
            assert body["error"]["code"] == "invalid_api_key"

            r_wrong = await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
            assert r_wrong.status == 401

            r_ok = await client.get("/v1/models", headers={"Authorization": "Bearer sk-test-token-123"})
            assert r_ok.status == 200
            data = await r_ok.json()
            assert data["object"] == "list"
            assert any(m["id"] == "demo_llm.safetensors" for m in data["data"])
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 3. /v1/chat/completions (Non-Streaming + True SSE Streaming) & /v1/completions
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_chat_completions_non_streaming_and_sse_streaming():
    clip, qwen4, tok = _make_fake_qwen4_clip(["thinking", " step", "</think>", "Hello", " world", "!"])
    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            # Non-streaming with thinking enabled -> separates reasoning_content & content
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Say hello"}],
                    "enable_thinking": True,
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["object"] == "chat.completion"
            msg = data["choices"][0]["message"]
            assert msg["reasoning_content"] == "thinking step"
            assert msg["content"] == "Hello world!"
            assert data["choices"][0]["finish_reason"] == "stop"
            assert data["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0
            assert "timings" in data

            # Reset scripted sequence and test true SSE streaming
            vocab = tok.get_vocab()
            qwen4.set_scripted_ids(
                [vocab[p] for p in ("thinking", "</think>", "Hello", "!")] + [vocab["<|im_end|>"]]
            )
            resp_s = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Stream hello"}],
                    "enable_thinking": True,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "stream": True,
                },
            )
            assert resp_s.status == 200
            assert "text/event-stream" in resp_s.headers["Content-Type"]
            raw = await resp_s.text()
            lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
            assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
            reasoning_streamed = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
            content_streamed = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            assert reasoning_streamed == "thinking"
            assert content_streamed == "Hello!"
            assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
            assert "usage" in chunks[-1]
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_completions_endpoint_non_streaming_and_streaming():
    clip, qwen4, tok = _make_fake_qwen4_clip(["Hello", " world"])
    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/completions",
                json={"model": "tiny-qwen4", "prompt": "Say:", "temperature": 0.0, "max_tokens": 16},
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["object"] == "text_completion"
            assert data["choices"][0]["text"] == "Hello world"

            vocab = tok.get_vocab()
            qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
            resp_s = await client.post(
                "/v1/completions",
                json={"model": "tiny-qwen4", "prompt": "Answer:", "temperature": 0.0, "max_tokens": 16, "stream": True},
            )
            assert resp_s.status == 200
            raw = await resp_s.text()
            lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
            assert "".join(c["choices"][0]["text"] for c in chunks) == "42"
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 4. Tools, XML/JSON Parsing + Schema Coercion, tool_choice="none", Grammar FSM
# ---------------------------------------------------------------------------
def test_xml_and_json_tool_call_parsing_and_coercion():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    schemas = build_tool_param_schemas(tools)
    xml_text = (
        "Let me check.\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "<parameter=metric>\ntrue\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    rem, calls = extract_tool_calls(xml_text, schemas)
    assert rem == "Let me check."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris", "days": 3, "metric": True}

    json_text = '<tool_call>{"name": "calc", "arguments": {"x": 7}}</tool_call>'
    rem2, calls2 = extract_tool_calls(json_text, schemas)
    assert rem2 == ""
    assert len(calls2) == 1
    assert calls2[0]["function"]["name"] == "calc"
    assert json.loads(calls2[0]["function"]["arguments"]) == {"x": 7}


@pytest.mark.asyncio
async def test_prefix_preserving_tool_choice_none_and_tool_calls_response():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather forecast.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    clip, qwen4, tok = _make_fake_qwen4_clip(
        [
            "<tool_call>",
            "<function=get_weather>",
            "<parameter=city>",
            "Paris",
            "</parameter>",
            "<parameter=days>",
            "3",
            "</parameter>",
            "<parameter=metric>",
            "true",
            "</parameter>",
            "</function>",
            "</tool_call>",
        ]
    )
    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            # 1) tool_choice="auto" emits structured tool_call with coerced types
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {"role": "system", "content": "You are a helpful weather assistant."},
                        {"role": "user", "content": "Weather in Paris for 3 days?"},
                    ],
                    "tools": tools,
                    "tool_choice": "auto",
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            assert r1.status == 200
            d1 = await r1.json()
            assert d1["choices"][0]["finish_reason"] == "tool_calls"
            tc = d1["choices"][0]["message"]["tool_calls"][0]
            assert tc["function"]["name"] == "get_weather"
            assert json.loads(tc["function"]["arguments"]) == {"city": "Paris", "days": 3, "metric": True}

            # 2) Switch to tool_choice="none" on same conversation:
            #    # Tools stays in prefix -> prefix cache STILL HITS, and <tool_call> token is masked!
            vocab = tok.get_vocab()
            qwen4.set_scripted_ids([vocab["<tool_call>"], vocab["<|im_end|>"]])
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {"role": "system", "content": "You are a helpful weather assistant."},
                        {"role": "user", "content": "Weather in Paris for 3 days?"},
                    ],
                    "tools": tools,
                    "tool_choice": "none",
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r2.status == 200
            d2 = await r2.json()
            # Prefix cache hit from Turn 1's pinned root snapshot!
            assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            # <tool_call> was masked to -inf, so fallback token was chosen instead
            assert "tool_calls" not in d2["choices"][0]["message"]
            assert d2["choices"][0]["message"]["content"] == "No tool used."
    finally:
        manager.close()


def test_tool_call_grammar_fsm_passive_outside_and_constrains_inside():
    tok = TinyHFTokenizer()
    vocab = tok.get_vocab()
    gvocab = GrammarVocabIndex.from_hf_tokenizer(tok, vocab["</tool_call>"])
    fsm = ToolCallGrammarFSM(
        gvocab,
        {"get_weather": {"city": "string"}},
        vocab["<tool_call>"],
        vocab["</tool_call>"],
    )
    assert not fsm.active
    assert fsm.allowed_token_ids() is None
    fsm.on_token(vocab["<tool_call>"])
    assert fsm.active
    allowed = fsm.allowed_token_ids()
    assert allowed is not None
    assert vocab["<function=get_weather>"] in allowed
    assert vocab["Hello"] not in allowed
    fsm.on_token(vocab["</tool_call>"])
    assert not fsm.active


# ---------------------------------------------------------------------------
# 5. Pinned Root-Prefix Cache + Multi-Turn Reuse + SHA256 VLM Image Isolation
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_pinned_root_prefix_and_multiturn_cache_and_vlm_sha256_isolation():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Lookup facts in a knowledge base.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            },
        }
    ]
    clip, qwen4, tok = _make_fake_qwen4_clip(["Hello", "!"])
    # Small session cap (max_slots=3) to test both multi-turn reuse and pinned root survival under churn
    manager = OpenAIModelManager(prefix_cache_slots=3)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    sys_msg = {"role": "system", "content": "You are a precise assistant following strict formatting rules."}
    root_text = compute_root_prefix_text([sys_msg, {"role": "user", "content": "q1"}], effort="off", tools=tools)
    assert "# Tools" in root_text and "strict formatting rules" in root_text

    try:
        async with TestClient(TestServer(app)) as client:
            vocab = tok.get_vocab()

            # Turn 1 (Conversation A): cold -> saves pinned root snapshot + session snapshot
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [sys_msg, {"role": "user", "content": "Conversation A question one."}],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r1.status == 200
            d1 = await r1.json()
            assert d1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert manager.prefix_cache.stats()["root_slots_used"] == 1

            # Turn 1 of NEW Conversation B (same system + tools): hits pinned root!
            qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [sys_msg, {"role": "user", "content": "Brand new conversation B query."}],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r2.status == 200
            d2 = await r2.json()
            root_cached = d2["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert root_cached > 0
            assert manager.prefix_cache.root_hits >= 1

            # Turn 2 of Conversation A: hits longer multi-turn session snapshot (> root_cached)!
            qwen4.set_scripted_ids([vocab[" answer"], vocab["<|im_end|>"]])
            r3 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        sys_msg,
                        {"role": "user", "content": "Conversation A question one."},
                        {"role": "assistant", "content": "Hello!"},
                        {"role": "user", "content": "Follow-up on A."},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r3.status == 200
            d3 = await r3.json()
            assert d3["usage"]["prompt_tokens_details"]["cached_tokens"] > root_cached

            # Saturate session LRU slots with unrelated conversations; pinned root must survive!
            for idx in range(4):
                qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
                rc = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "tiny-qwen4",
                        "messages": [{"role": "user", "content": f"Unrelated churn session {idx}"}],
                        "temperature": 0.0,
                        "max_tokens": 4,
                    },
                )
                assert rc.status == 200
            assert manager.prefix_cache.stats()["root_slots_used"] == 1
            qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
            r_after_churn = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [sys_msg, {"role": "user", "content": "Brand new conversation C after churn."}],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert r_after_churn.status == 200
            d_after = await r_after_churn.json()
            assert d_after["usage"]["prompt_tokens_details"]["cached_tokens"] == root_cached

            # Multimodal VLM SHA256 isolation: two different images with identical prompt text
            red_uri = _png_data_uri((255, 0, 0))
            blue_uri = _png_data_uri((0, 0, 255))

            qwen4.set_scripted_ids([vocab["Hello"], vocab["<|im_end|>"]])
            rv1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": red_uri}},
                                {"type": "text", "text": "Describe this image."},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert rv1.status == 200
            assert len(manager.vision_cache) == 1

            # Same text, DIFFERENT image -> must NOT collide on red image's visual prefix slots!
            qwen4.set_scripted_ids([vocab["Hello"], vocab["<|im_end|>"]])
            rv2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": blue_uri}},
                                {"type": "text", "text": "Describe this image."},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert rv2.status == 200
            dv2 = await rv2.json()
            assert len(manager.vision_cache) == 2
            # Only pre-image header tokens could ever match, never the visual slots or post-image text
            assert dv2["usage"]["prompt_tokens_details"]["cached_tokens"] == 0

            # Follow-up with SAME red image -> reuses red image prefix snapshot!
            qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
            rv3 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": red_uri}},
                                {"type": "text", "text": "Describe this image."},
                            ],
                        },
                        {"role": "assistant", "content": "Hello"},
                        {"role": "user", "content": "What color is it?"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert rv3.status == 200
            dv3 = await rv3.json()
            assert dv3["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    finally:
        manager.close()


def test_remote_image_disabled_by_default_and_ssrf_guard():
    # Remote HTTP(S) disabled by default
    with pytest.raises(OpenAIAPIError) as exc_info:
        load_image_with_hash("https://example.com/test.png", allow_remote_images=False)
    assert exc_info.value.status == 400

    # Even when opted in, loopback/private/link-local addresses are blocked
    for blocked in ("http://127.0.0.1/secret.png", "http://169.254.169.254/latest/meta-data/"):
        with pytest.raises(OpenAIAPIError) as exc_ssrf:
            load_image_with_hash(blocked, allow_remote_images=True)
        assert exc_ssrf.value.status == 400


# ---------------------------------------------------------------------------
# 6. ComfyUI model_management.free_memory() Coexistence & Recovery Test
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_free_memory_evicts_openai_caches_and_graphs_and_recovers():
    tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
    clip, qwen4, tok = _make_fake_qwen4_clip(["Hello", " world"])
    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            # 1) Serve an initial request (populates prefix_cache, root_entries, vision_cache, persist_cuda_graphs)
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {"role": "system", "content": "System prompt for cache lifecycle verification."},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": _png_data_uri((10, 20, 30))}},
                                {"type": "text", "text": "Hello"},
                            ],
                        },
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r1.status == 200
            assert manager.prefix_cache.stats()["slots_used"] > 0
            assert manager.prefix_cache.stats()["root_slots_used"] == 1
            assert len(manager.vision_cache) == 1
            assert qwen4.persist_cuda_graphs is True

            # Simulate a captured graph entry on qwen4.model
            qwen4.model._whole_graph = {"graph": None, "signature": ("fake",)}
            prev_invalidations = qwen4.invalidate_calls

            # 2) free_memory with keep_loaded=[LoadedModel(clip.patcher)] must NOT evict our own caches!
            mm.free_memory(1e12, torch.device("cpu"), keep_loaded=[mm.LoadedModel(clip.patcher)])
            assert manager.prefix_cache.stats()["slots_used"] > 0
            assert len(manager.vision_cache) == 1
            assert qwen4.model._whole_graph is not None

            # 3) Downstream diffusion/video model requests VRAM -> free_memory(keep_loaded=[])
            mm.free_memory(1e30, torch.device("cpu"), keep_loaded=[])

            # Prove ZERO lingering GPU caches or captured graphs!
            assert manager.prefix_cache.stats()["slots_used"] == 0
            assert manager.prefix_cache.stats()["root_slots_used"] == 0
            assert len(manager.vision_cache) == 0
            assert qwen4.model._whole_graph is None
            assert qwen4.persist_cuda_graphs is False
            assert qwen4.invalidate_calls > prev_invalidations

            # 4) Subsequent /v1/chat/completions request cleanly recovers and repopulates caches!
            vocab = tok.get_vocab()
            qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {"role": "system", "content": "System prompt for cache lifecycle verification."},
                        {"role": "user", "content": "Recover after diffusion workflow."},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r2.status == 200
            d2 = await r2.json()
            assert d2["choices"][0]["message"]["content"] == "42"
            assert manager.prefix_cache.stats()["root_slots_used"] == 1
            assert qwen4.persist_cuda_graphs is True
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_busy_comfy_workflow_returns_503_on_timeout():
    clip, _, _ = _make_fake_qwen4_clip(["Hello"])
    fake_queue = SimpleNamespace(get_current_queue_volatile=lambda: (["active_workflow"], []))
    fake_server = SimpleNamespace(prompt_queue=fake_queue)
    manager = OpenAIModelManager(prompt_server=fake_server, workflow_wait_timeout_s=0.05)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(prompt_server=fake_server, manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"model": "tiny-qwen4", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert resp.status == 503
            body = await resp.json()
            assert body["error"]["code"] == "server_busy"
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 7. Generic BaseGenerate Fallback (Non-Qwen4 Text Encoders)
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_generic_base_generate_fallback():
    tok = TinyHFTokenizer()
    vocab = tok.get_vocab()

    class _FakeGenericTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(config=SimpleNamespace(stop_tokens=[vocab["<|im_end|>"]]))

    tr = _FakeGenericTransformer()
    cond_stage = SimpleNamespace(llama=SimpleNamespace(transformer=tr))
    patcher = mp.ModelPatcher(torch.nn.Linear(4, 4), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    generic_clip = SimpleNamespace(
        cond_stage_model=cond_stage,
        patcher=patcher,
        tokenizer=SimpleNamespace(llama=SimpleNamespace(tokenizer=tok)),
        tokenize=lambda text, **kw: {"llama": [[(tid, 1.0) for tid in tok.encode(text)]]},
        generate=lambda tokens, **kw: [vocab["Hello"], vocab["!"], vocab["<|im_end|>"]],
        decode=lambda ids, skip_special_tokens=True: tok.decode(ids, skip_special_tokens=skip_special_tokens),
    )

    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("generic-llama", generic_clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "generic-llama",
                    "messages": [{"role": "user", "content": "Say hi"}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                },
            )
            assert resp.status == 200
            data = await resp.json()
            assert data["choices"][0]["message"]["content"] == "Hello!"
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 8. Deterministic Hot-Trace NVTX + cudaProfilerApi Hook Verification
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_nvtx_hot_trace_ranges_and_profiler_bracketing():
    clip, _, _ = _make_fake_qwen4_clip(["Hello", " world", "!"])
    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("tiny-qwen4", clip)

    events: list[tuple[str, str]] = []

    def _trace_factory(enabled: bool, cuda_prof: bool | None) -> HotTraceContext:
        return HotTraceContext(
            enabled=enabled,
            cuda_profiler_range=cuda_prof,
            nvtx_push=lambda name: events.append(("push", name)),
            nvtx_pop=lambda: events.append(("pop", "")),
            profiler_start=lambda: events.append(("profiler", "start")),
            profiler_stop=lambda: events.append(("profiler", "stop")),
        )

    routes = OpenAIRoutes(manager=manager, trace_factory=_trace_factory)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Trace me"}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                    "extra_body": {"nvtx_trace": True},
                },
            )
            assert resp.status == 200
    finally:
        manager.close()

    pushes = [name for kind, name in events if kind == "push"]
    pops = [kind for kind, _ in events if kind == "pop"]
    assert len(pushes) == len(pops)
    assert "openai.request" in pushes
    assert "openai.prefill" in pushes
    assert "openai.prefill_chunk_0" in pushes
    assert "openai.first_token" in pushes
    assert "openai.decode_total" in pushes
    assert "openai.decode_step_1" in pushes

    # Verify cudaProfilerStart/Stop strictly brackets hot steady-state decode (after first_token)
    idx_first_tok = events.index(("push", "openai.first_token"))
    idx_prof_start = events.index(("profiler", "start"))
    idx_step1 = events.index(("push", "openai.decode_step_1"))
    idx_prof_stop = events.index(("profiler", "stop"))
    assert idx_first_tok < idx_prof_start < idx_step1 < idx_prof_stop


# ---------------------------------------------------------------------------
# 9. /v1/health Endpoint & Auth
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_health_endpoint_status_and_auth():
    clip, _, _ = _make_fake_qwen4_clip(["Hello"])
    manager = OpenAIModelManager(prefix_cache_slots=4, mtp_mode="auto", mtp_k=3, max_batch_size=8)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager, api_key="health-secret")
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            r_unauth = await client.get("/v1/health")
            assert r_unauth.status == 401

            r_ok = await client.get("/v1/health", headers={"Authorization": "Bearer health-secret"})
            assert r_ok.status == 200
            data = await r_ok.json()
            assert data["status"] == "ok"
            assert data["model"] == "tiny-qwen4"
            assert data["loaded"] is True
            assert data["mtp_mode"] == "auto"
            assert data["mtp_k"] == 3
            assert data["batched_decode"]["enabled"] is True
            assert data["batched_decode"]["configured_max_batch"] == 8
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 10. Real CPU Qwen4 Batched Decode Parity (B=2/4/8 vs B=1, SSE, Compaction)
# ---------------------------------------------------------------------------
def _make_real_deterministic_qwen4_clip(seed: int = 1234) -> tuple[SimpleNamespace, qwen4_mod.Qwen4, TinyHFTokenizer]:
    """Build a real tiny CPU Qwen4 (GDN + QSA with indexer) with deterministic real weights."""
    torch.manual_seed(seed)
    tok = TinyHFTokenizer()
    for i in range(64, 240):
        tok._id2tok.setdefault(i, f"w{i}")
    cfg = _make_tiny_qwen4_config()
    cfg.update(
        {
            "indexer_n_heads": 2,
            "indexer_head_dim": 16,
            "indexer_compress_ratio": 4,
            "indexer_budget": 16,
        }
    )
    qwen4 = qwen4_mod.Qwen4(
        cfg,
        dtype=torch.float32,
        device=torch.device("cpu"),
        operations=comfy_ops.disable_weight_init,
    )
    with torch.no_grad():
        for p in qwen4.parameters():
            if p.is_meta or not torch.isfinite(p).all():
                p.data = torch.randn_like(p, device="cpu", dtype=torch.float32) * 0.05
            else:
                p.normal_(0.0, 0.05)

    class _RealCondStage(torch.nn.Module):
        def __init__(self, tr):
            super().__init__()
            self.qwen4 = SimpleNamespace(transformer=tr)
            self._tr = tr

    cond_stage = _RealCondStage(qwen4)
    patcher = mp.ModelPatcher(cond_stage, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    def _tokenize(text: str, images=None, skip_template=False, min_length=1):
        ids = tok.encode(text)
        return {"qwen4": [[(tid, 1.0) for tid in ids]]}

    clip = SimpleNamespace(
        cond_stage_model=cond_stage,
        patcher=patcher,
        tokenizer=SimpleNamespace(qwen4=SimpleNamespace(tokenizer=tok)),
        tokenize=_tokenize,
        decode=lambda ids, skip_special_tokens=True: tok.decode(ids, skip_special_tokens=skip_special_tokens),
    )
    return clip, qwen4, tok


@pytest.mark.asyncio
async def test_batched_decode_b2_b4_b8_exact_parity_vs_b1_and_sse_streaming():
    clip, _, _ = _make_real_deterministic_qwen4_clip(seed=777)

    prompts = [
        "alpha",
        "beta gamma delta",
        "one two three four five six",
        "short msg",
        "another independent user query with different length",
        "epsilon zeta",
        "final prompt seven tokens long here",
        "omega",
    ]

    # Step 1: Collect exact B=1 ground-truth outputs sequentially
    mgr_b1 = OpenAIModelManager(prefix_cache_slots=4, max_batch_size=1, batch_kv_cap=256)
    mgr_b1.attach_loaded_clip("real-tiny-qwen4", clip)
    routes_b1 = OpenAIRoutes(manager=mgr_b1)
    app_b1 = web.Application()
    routes_b1.register_routes(app_b1)

    b1_outputs: list[str] = []
    try:
        async with TestClient(TestServer(app_b1)) as client:
            for p in prompts:
                r = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "real-tiny-qwen4",
                        "messages": [{"role": "user", "content": p}],
                        "temperature": 0.0,
                        "max_tokens": 6,
                    },
                )
                assert r.status == 200
                body = await r.json()
                assert body["timings"]["batched"] is False
                b1_outputs.append(body["choices"][0]["message"]["content"])
    finally:
        mgr_b1.close()

    # Step 2: Run B=2, B=4 (mixed streaming + non-streaming), and B=8 concurrently
    mgr_batched = OpenAIModelManager(
        prefix_cache_slots=16,
        max_batch_size=8,
        batch_kv_cap=256,
        batch_coalesce_ms=30.0,
    )
    mgr_batched.attach_loaded_clip("real-tiny-qwen4", clip)
    routes_b = OpenAIRoutes(manager=mgr_batched)
    app_b = web.Application()
    routes_b.register_routes(app_b)

    try:
        async with TestClient(TestServer(app_b)) as client:
            # B=2 exact parity
            r2 = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "real-tiny-qwen4",
                            "messages": [{"role": "user", "content": prompts[i]}],
                            "temperature": 0.0,
                            "max_tokens": 6,
                            "logprobs": True,
                            "top_logprobs": 2,
                        },
                    )
                    for i in range(2)
                ]
            )
            b2_bodies = [await r.json() for r in r2]
            assert [b["choices"][0]["message"]["content"] for b in b2_bodies] == b1_outputs[:2]
            assert any(b["timings"]["batched"] for b in b2_bodies)

            for body in b2_bodies:
                choice = body["choices"][0]
                entries = choice["logprobs"]["content"]
                assert "".join(e["token"] for e in entries) == choice["message"]["content"]
                assert entries and all(e["token"] == e["top_logprobs"][0]["token"] for e in entries)

            # B=4 with concurrent SSE streaming + continuous arrival/exit (different max_tokens)
            async def _fetch_sse(prompt_str: str, max_tok: int) -> str:
                async with client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "real-tiny-qwen4",
                        "messages": [{"role": "user", "content": prompt_str}],
                        "temperature": 0.0,
                        "max_tokens": max_tok,
                        "stream": True,
                    },
                ) as resp:
                    assert resp.status == 200
                    text = await resp.text()
                parts = []
                for line in text.splitlines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    chunk = json.loads(line[6:])
                    delta = chunk["choices"][0]["delta"]
                    if "content" in delta:
                        parts.append(delta["content"])
                return "".join(parts)

            sse_texts = await asyncio.gather(*[_fetch_sse(prompts[i], 6) for i in range(4)])
            assert sse_texts == b1_outputs[:4]

            # B=8 full concurrent batch parity (independent kv_pos, zero cross-slot leakage)
            r8 = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "real-tiny-qwen4",
                            "messages": [{"role": "user", "content": prompts[i]}],
                            "temperature": 0.0,
                            "max_tokens": 6,
                        },
                    )
                    for i in range(8)
                ]
            )
            b8_bodies = [await r.json() for r in r8]
            assert [b["choices"][0]["message"]["content"] for b in b8_bodies] == b1_outputs
            assert max(b["timings"]["batch_size_peak"] for b in b8_bodies) >= 4

            # Verify continuous slot compaction + arrival/exit when 6 requests share max_batch=4
            mgr_compact = OpenAIModelManager(
                prefix_cache_slots=8,
                max_batch_size=4,
                batch_kv_cap=256,
                batch_coalesce_ms=25.0,
            )
            mgr_compact.attach_loaded_clip("real-tiny-qwen4", clip)
            routes_c = OpenAIRoutes(manager=mgr_compact)
            app_c = web.Application()
            routes_c.register_routes(app_c)
            try:
                async with TestClient(TestServer(app_c)) as client_c:
                    max_toks = [2, 6, 3, 6, 6, 6]
                    rc = await asyncio.gather(
                        *[
                            client_c.post(
                                "/v1/chat/completions",
                                json={
                                    "model": "real-tiny-qwen4",
                                    "messages": [{"role": "user", "content": prompts[i]}],
                                    "temperature": 0.0,
                                    "max_tokens": max_toks[i],
                                },
                            )
                            for i in range(6)
                        ]
                    )
                    bc = [await r.json() for r in rc]
                    assert all(r.status == 200 for r in rc)
                    # Slots with max_tokens=6 match B=1 ground truth exactly even after compaction!
                    for idx in (1, 3, 4, 5):
                        assert bc[idx]["choices"][0]["message"]["content"] == b1_outputs[idx]
            finally:
                mgr_compact.close()

            # Verify Turn 2 following batched Turn 1 reuses HybridPrefixCache
            turn2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "real-tiny-qwen4",
                    "messages": [
                        {"role": "user", "content": prompts[0]},
                        {"role": "assistant", "content": b1_outputs[0]},
                        {"role": "user", "content": "follow up question"},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 4,
                },
            )
            assert turn2.status == 200
            t2_body = await turn2.json()
            assert t2_body["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
    finally:
        mgr_batched.close()


# ---------------------------------------------------------------------------
# 11. free_memory() Evicts BOTH PrefixCache AND Batched Pool + CUDA Graphs
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_free_memory_evicts_batched_pool_and_graphs_and_recovers():
    clip, qwen4, _ = _make_real_deterministic_qwen4_clip(seed=42)
    manager = OpenAIModelManager(
        prefix_cache_slots=8,
        max_batch_size=4,
        batch_kv_cap=256,
        batch_coalesce_ms=25.0,
    )
    manager.attach_loaded_clip("real-tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            # Populate both HybridPrefixCache and _batched_kv_model
            resps = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "real-tiny-qwen4",
                            "messages": [{"role": "user", "content": f"batch prompt {i}"}],
                            "temperature": 0.0,
                            "max_tokens": 5,
                        },
                    )
                    for i in range(3)
                ]
            )
            assert all(r.status == 200 for r in resps)
            assert manager._batched_kv_model is not None
            assert manager.prefix_cache.stats()["slots_used"] >= 1

            # Plant a dummy captured batched graph to confirm invalidate_cuda_graphs resets it
            reset_flag = {"called": False}

            class _DummyGraph:
                def reset(self):
                    reset_flag["called"] = True

            qwen4.model._batched_whole_graphs[4] = {"graph": _DummyGraph()}

            # Trigger ComfyUI memory pressure reclamation
            mm.free_memory(10**15, torch.device("cpu"), keep_loaded=[])
            assert manager._batched_kv_model is None
            assert manager.prefix_cache.stats()["slots_used"] == 0
            assert len(qwen4.model._batched_whole_graphs) == 0
            assert reset_flag["called"] is True

            # Verify seamless auto-recovery on the next concurrent burst
            resps2 = await asyncio.gather(
                *[
                    client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "real-tiny-qwen4",
                            "messages": [{"role": "user", "content": f"recovery prompt {i}"}],
                            "temperature": 0.0,
                            "max_tokens": 5,
                        },
                    )
                    for i in range(2)
                ]
            )
            assert all(r.status == 200 for r in resps2)
            assert manager._batched_kv_model is not None
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 12. Duck-Typed 12 GB Split-Layer st16 Slab Graph Dispatch
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_duck_typed_12gb_slab_graph_dispatch():
    clip, qwen4, tok = _make_fake_qwen4_clip(["Hello", " world", "!"])
    vocab = tok.get_vocab()
    slab_calls: list[tuple[int, int, int]] = []
    slab_tokens = [vocab[" world"], vocab["!"], vocab["<|im_end|>"]]

    def _validate_slab(device, exec_dtype, past_key_values, ple_state, has_padding_mask=False):
        return ("slab", str(device), str(exec_dtype), 0, 0, 512)

    def _run_slab(sig, host_tok_id, kv_pos, kv_seqlen, rope_pos_int, pkv, ple, exec_dtype, kv_cap, counters, sink_len=0):
        idx = len(slab_calls)
        slab_calls.append((host_tok_id, kv_pos, rope_pos_int))
        tid = slab_tokens[idx] if idx < len(slab_tokens) else vocab["<|im_end|>"]
        logits = torch.full((1, 256), -10.0, dtype=torch.float32)
        logits[0, tid] = 20.0
        next_tok = torch.tensor([[tid]], dtype=torch.long)
        return logits, next_tok

    qwen4.model._validate_slab_graph_eligibility = _validate_slab
    qwen4.model._run_slab_graph_step = _run_slab

    manager = OpenAIModelManager(prefix_cache_slots=4, max_batch_size=1)
    manager.attach_loaded_clip("slab-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "slab-qwen4",
                    "messages": [{"role": "user", "content": "Hi from 12GB GPU"}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert resp.status == 200
            body = await resp.json()
            assert body["choices"][0]["message"]["content"] == "Hello world!"
            assert body["timings"]["slab_graph_used"] is True
            assert len(slab_calls) == 3
            assert manager.prefix_cache.stats()["slots_used"] >= 1
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 13. Native MTP Sidecar Discovery, extra_body={"mtp": ...}, and thinking_max_tokens
# ---------------------------------------------------------------------------
def test_mtp_sidecar_discovery_and_mode_resolution(tmp_path):
    ckpt = tmp_path / "qwen4_35b_a3b_nvfp4.safetensors"
    ckpt.write_bytes(b"main")

    # 1. No sibling sidecar -> None
    assert _discover_mtp_sidecar(str(ckpt)) is None

    # 2. Sibling qwen4_mtp_nvfp4.safetensors auto-detected
    generic_mtp = tmp_path / "qwen4_mtp_nvfp4.safetensors"
    generic_mtp.write_bytes(b"mtp")
    assert _discover_mtp_sidecar(str(ckpt)) == str(generic_mtp)

    # 3. Stem-matched <stem>_mtp*.safetensors takes precedence over generic name
    stem_mtp = tmp_path / "qwen4_35b_a3b_nvfp4_mtp_k3.safetensors"
    stem_mtp.write_bytes(b"stem-mtp")
    assert _discover_mtp_sidecar(str(ckpt)) == str(stem_mtp)

    # 4. Explicit --openai-mtp-path takes highest precedence
    explicit_mtp = tmp_path / "custom_mtp.safetensors"
    explicit_mtp.write_bytes(b"explicit")
    assert _discover_mtp_sidecar(str(ckpt), str(explicit_mtp)) == str(explicit_mtp)

    # 5. Mode & per-request extra_body={"mtp": ...} resolution
    mgr = OpenAIModelManager(mtp_mode="auto", mtp_k=3)
    try:
        # When no MTP loaded -> always off
        assert mgr._resolve_mtp_request(None) == (0, False, "off")
        mgr._mtp_loaded = True
        assert mgr._resolve_mtp_request(None) == (3, True, "auto(k3)")
        assert mgr._resolve_mtp_request("off") == (0, False, "off")
        assert mgr._resolve_mtp_request(False) == (0, False, "off")
        assert mgr._resolve_mtp_request(2) == (2, False, "k2")
        assert mgr._resolve_mtp_request("4") == (4, False, "k4")
        assert mgr._resolve_mtp_request("auto") == (3, True, "auto(k3)")
    finally:
        mgr.close()


@pytest.mark.asyncio
async def test_thinking_max_tokens_hard_cap_in_b1_and_batched():
    clip, qwen4, _ = _make_fake_qwen4_clip(["thinking", " step", " step", " step", " answer"])
    manager = OpenAIModelManager(prefix_cache_slots=4, max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Think briefly"}],
                    "temperature": 0.0,
                    "max_tokens": 10,
                    "reasoning": {"effort": "medium", "max_tokens": 2},
                },
            )
            assert resp.status == 200
            body = await resp.json()
            assert body["timings"]["thinking_cap_hit"] is True
            assert body["timings"]["thinking_max_tokens"] == 2
            assert body["choices"][0]["message"]["reasoning_content"] == "thinking step"
            assert "answer" in body["choices"][0]["message"]["content"]
    finally:
        manager.close()


# ---------------------------------------------------------------------------
# 14. Dual-Use ComfyUI /prompt + /v1/chat/completions Coexistence
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_dual_use_comfy_prompt_coexistence_waits_and_completes():
    clip, _, _ = _make_fake_qwen4_clip(["Hello", "!"])
    ps = server.PromptServer(None, MagicMock(enabled=False))

    # Simulate an active ComfyUI /prompt job that completes after 150 ms
    ps.prompt_queue.currently_running[1] = (0, "fake-prompt-id", {}, {}, [])

    def _finish_prompt_soon() -> None:
        time.sleep(0.15)
        ps.prompt_queue.currently_running.clear()

    t = threading.Thread(target=_finish_prompt_soon, daemon=True)
    t.start()

    manager = OpenAIModelManager(prompt_server=ps, workflow_wait_timeout_s=5.0, max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            t0 = time.monotonic()
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Wait for workflow"}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            elapsed = time.monotonic() - t0
            assert resp.status == 200
            assert elapsed >= 0.12
            body = await resp.json()
            assert body["choices"][0]["message"]["content"] == "Hello!"
    finally:
        t.join(timeout=2.0)
        manager.close()


@pytest.mark.asyncio
async def test_unload_all_models_sets_unloading_guard_and_blocks_requests(monkeypatch):
    clip, _, _ = _make_fake_qwen4_clip(["Hello", "!"])
    ps = server.PromptServer(None, MagicMock(enabled=False))
    manager = OpenAIModelManager(prompt_server=ps, workflow_wait_timeout_s=5.0, max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    entered = threading.Event()
    release = threading.Event()
    observed_inside: list[tuple[bool, bool]] = []

    def _slow_free_memory(*_args, **_kwargs):
        observed_inside.append((mm.is_unloading_models(), manager._is_comfy_prompt_running()))
        entered.set()
        release.wait(timeout=5.0)

    monkeypatch.setattr(mm, "get_all_torch_devices", lambda: [torch.device("cpu")])
    monkeypatch.setattr(mm, "free_memory", _slow_free_memory)

    try:
        assert mm.is_unloading_models() is False
        assert manager._is_comfy_prompt_running() is False

        unload_thread = threading.Thread(target=mm.unload_all_models, daemon=True)
        unload_thread.start()
        assert entered.wait(timeout=2.0)

        # While unload_all_models() is mid-flight, both helpers must report busy
        assert observed_inside == [(True, True)]
        assert mm.is_unloading_models() is True
        assert manager._is_comfy_prompt_running() is True

        # A request arriving mid-/free must cooperatively yield until unload finishes
        def _finish_unload_soon() -> None:
            time.sleep(0.15)
            release.set()

        releaser = threading.Thread(target=_finish_unload_soon, daemon=True)
        releaser.start()

        async with TestClient(TestServer(app)) as client:
            t0 = time.monotonic()
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Wait for /free unload"}],
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            elapsed = time.monotonic() - t0
            assert resp.status == 200
            assert elapsed >= 0.12
            body = await resp.json()
            assert body["choices"][0]["message"]["content"] == "Hello!"

        unload_thread.join(timeout=2.0)
        releaser.join(timeout=2.0)
        assert mm.is_unloading_models() is False
        assert manager._is_comfy_prompt_running() is False

        # Exception inside free_memory must still reset unloading state via finally
        def _boom_free_memory(*_args, **_kwargs):
            raise RuntimeError("simulated free error")

        monkeypatch.setattr(mm, "free_memory", _boom_free_memory)
        with pytest.raises(RuntimeError, match="simulated free error"):
            mm.unload_all_models()
        assert mm.is_unloading_models() is False
        assert manager._is_comfy_prompt_running() is False
    finally:
        release.set()
        manager.close()


# ---------------------------------------------------------------------------
# 14. Opt-In continue_final_message and prefill_thinking Support
# ---------------------------------------------------------------------------
def test_build_chat_prompt_prefill_thinking_and_continue_final_message():
    base_msgs = [
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "Check weather in Paris."},
    ]
    tok = TinyHFTokenizer()

    # Normal thinking prompt ends with <|im_start|>assistant\n<think>
    normal_prompt, _, normal_opens, normal_prefill = build_chat_prompt(base_msgs, effort="high")
    assert normal_opens is True
    assert normal_prefill == ""
    assert normal_prompt.endswith("<|im_start|>assistant\n<think>")

    # prefill_thinking="Plan: call tool X" appends <think>\n...\n</think>\n after <|im_start|>assistant\n
    prefill_prompt, _, prefill_opens, prefill_ap = build_chat_prompt(
        base_msgs, effort="high", prefill_thinking="Plan: call tool X"
    )
    assert prefill_opens is False
    assert prefill_ap == ""
    assert prefill_prompt.endswith("<|im_start|>assistant\n<think>\nPlan: call tool X\n</think>\n")
    # Exact token prefix up to <|im_start|>assistant\n<think> matches normal thinking prompt for KV cache reuse
    normal_ids = tok.encode(normal_prompt)
    prefill_ids = tok.encode(prefill_prompt)
    assert prefill_ids[: len(normal_ids)] == normal_ids
    assert prefill_ids[len(normal_ids) :] == tok.encode("\nPlan: call tool X\n</think>\n")

    # Empty string prefill_thinking="" emits <think></think>
    empty_prompt, _, empty_opens, _ = build_chat_prompt(base_msgs, effort="high", prefill_thinking="")
    assert empty_opens is False
    assert empty_prompt.endswith("<|im_start|>assistant\n<think></think>")

    # continue_final_message=True with closed <think>...</think>\n -> post-thinking, no <|im_end|> or extra header
    closed_msgs = base_msgs + [{"role": "assistant", "content": "<think>\nPlan: call tool X\n</think>\n"}]
    closed_prompt, _, closed_opens, closed_ap = build_chat_prompt(
        closed_msgs, effort="high", continue_final_message=True
    )
    assert closed_opens is False
    assert closed_ap == ""
    assert closed_prompt == prefill_prompt
    assert not closed_prompt.endswith("<|im_end|>\n")
    assert closed_prompt.count("<|im_start|>assistant\n") == 1

    # continue_final_message=True with unclosed <think> -> stays inside thinking
    partial_msgs = base_msgs + [{"role": "assistant", "content": "<think>\nStep 1: check"}]
    partial_prompt, _, partial_opens, _ = build_chat_prompt(
        partial_msgs, effort="high", continue_final_message=True
    )
    assert partial_opens is True
    assert partial_prompt.endswith("<|im_start|>assistant\n<think>\nStep 1: check")

    # continue_final_message=True preserves exact trailing whitespace
    prose_msgs = base_msgs + [{"role": "assistant", "content": "The answer is "}]
    prose_prompt, _, prose_opens, _ = build_chat_prompt(prose_msgs, effort="off", continue_final_message=True)
    assert prose_opens is False
    assert prose_prompt.endswith("<|im_start|>assistant\nThe answer is ")

    # Validation errors
    with pytest.raises(OpenAIAPIError) as exc_user:
        build_chat_prompt(base_msgs, effort="off", continue_final_message=True)
    assert exc_user.value.status == 400

    with pytest.raises(OpenAIAPIError) as exc_mutex:
        build_chat_prompt(closed_msgs, effort="high", continue_final_message=True, prefill_thinking="Plan")
    assert exc_mutex.value.status == 400

    with pytest.raises(OpenAIAPIError) as exc_mutex_empty:
        build_chat_prompt(closed_msgs, effort="high", continue_final_message=True, prefill_thinking="")
    assert exc_mutex_empty.value.status == 400

    with pytest.raises(OpenAIAPIError) as exc_type:
        build_chat_prompt(base_msgs, effort="off", prefill_thinking=123)  # type: ignore[arg-type]
    assert exc_type.value.status == 400


@pytest.mark.asyncio
async def test_prefill_thinking_post_think_tool_call_non_streaming_and_sse_streaming():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather forecast.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"},
                    },
                },
            },
        }
    ]
    tool_pieces = [
        "<tool_call>",
        "<function=get_weather>",
        "<parameter=city>",
        "Paris",
        "</parameter>",
        "<parameter=days>",
        "3",
        "</parameter>",
        "<parameter=metric>",
        "true",
        "</parameter>",
        "</function>",
        "</tool_call>",
    ]
    clip, qwen4, tok = _make_fake_qwen4_clip(["thinking", "</think>", "Hello"])
    vocab = tok.get_vocab()
    captured_prompts: list[str] = []
    orig_tokenize = clip.tokenize

    def _recording_tokenize(text: str, *args, **kwargs):
        captured_prompts.append(text)
        return orig_tokenize(text, *args, **kwargs)

    clip.tokenize = _recording_tokenize
    manager = OpenAIModelManager(prefix_cache_slots=4, max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    base_messages = [
        {"role": "system", "content": "You are a helpful weather assistant."},
        {"role": "user", "content": "Weather in Paris for 3 days?"},
    ]

    try:
        async with TestClient(TestServer(app)) as client:
            # 1) Warm KV prefix cache with normal thinking request up to <|im_start|>assistant\n<think>
            r_warm = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": base_messages,
                    "tools": tools,
                    "enable_thinking": True,
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            assert r_warm.status == 200

            # 2) Non-streaming with top-level prefill_thinking -> hits KV cache and extracts tool_calls post-think
            qwen4.set_scripted_ids([vocab[p] for p in tool_pieces] + [vocab["<|im_end|>"]])
            captured_prompts.clear()
            r_ns = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": base_messages,
                    "tools": tools,
                    "enable_thinking": True,
                    "prefill_thinking": "Plan: call tool X",
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            assert r_ns.status == 200
            assert any(
                p.endswith("<|im_start|>assistant\n<think>\nPlan: call tool X\n</think>\n")
                for p in captured_prompts
            )
            d_ns = await r_ns.json()
            assert d_ns["usage"]["prompt_tokens_details"]["cached_tokens"] > 0
            assert d_ns["choices"][0]["finish_reason"] == "tool_calls"
            msg_ns = d_ns["choices"][0]["message"]
            # Prefilled thinking lives in the prompt; generated reasoning_content is not fabricated
            assert "reasoning_content" not in msg_ns
            assert d_ns["usage"]["completion_tokens_details"]["reasoning_tokens"] == 0
            assert msg_ns["content"] is None
            assert len(msg_ns["tool_calls"]) == 1
            assert msg_ns["tool_calls"][0]["function"]["name"] == "get_weather"
            assert json.loads(msg_ns["tool_calls"][0]["function"]["arguments"]) == {
                "city": "Paris",
                "days": 3,
                "metric": True,
            }

            # 3) SSE streaming via chat_template_kwargs={"prefill_thinking": ...}
            qwen4.set_scripted_ids([vocab[p] for p in tool_pieces] + [vocab["<|im_end|>"]])
            captured_prompts.clear()
            r_sse = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": base_messages,
                    "tools": tools,
                    "enable_thinking": True,
                    "chat_template_kwargs": {"prefill_thinking": "Plan: call tool X"},
                    "logprobs": True,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "stream": True,
                },
            )
            assert r_sse.status == 200
            raw = await r_sse.text()
            assert any(
                p.endswith("<|im_start|>assistant\n<think>\nPlan: call tool X\n</think>\n")
                for p in captured_prompts
            )
            lines = [ln for ln in raw.splitlines() if ln.startswith("data: ")]
            assert lines[-1] == "data: [DONE]"
            chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
            assert all("reasoning_content" not in c["choices"][0]["delta"] for c in chunks)
            tc_deltas = [
                tc
                for c in chunks
                for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
            ]
            assert len(tc_deltas) == 1
            assert all("logprobs" not in c["choices"][0] for c in chunks if "tool_calls" in c["choices"][0]["delta"])
            assert tc_deltas[0]["function"]["name"] == "get_weather"
            assert json.loads(tc_deltas[0]["function"]["arguments"]) == {
                "city": "Paris",
                "days": 3,
                "metric": True,
            }
            assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

            # 4) Empty string prefill_thinking="" via top-level; stays strictly post-thinking even if model emits <think>
            qwen4.set_scripted_ids([vocab["<think>"], vocab["Hello"], vocab["!"], vocab["<|im_end|>"]])
            captured_prompts.clear()
            r_empty = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": base_messages,
                    "prefill_thinking": "",
                    "temperature": 0.0,
                    "max_tokens": 16,
                },
            )
            assert r_empty.status == 200
            assert any(p.endswith("<|im_start|>assistant\n<think></think>") for p in captured_prompts)
            d_empty = await r_empty.json()
            assert "reasoning_content" not in d_empty["choices"][0]["message"]
            assert d_empty["choices"][0]["message"]["content"] == "<think>Hello!"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_continue_final_message_closed_partial_and_validation_errors():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                    },
                },
            },
        }
    ]
    tool_pieces = [
        "<tool_call>",
        "<function=get_weather>",
        "<parameter=city>",
        "Paris",
        "</parameter>",
        "<parameter=days>",
        "3",
        "</parameter>",
        "</function>",
        "</tool_call>",
    ]
    clip, qwen4, tok = _make_fake_qwen4_clip(tool_pieces)
    vocab = tok.get_vocab()
    captured_prompts: list[str] = []
    orig_tokenize = clip.tokenize

    def _recording_tokenize(text: str, *args, **kwargs):
        captured_prompts.append(text)
        return orig_tokenize(text, *args, **kwargs)

    clip.tokenize = _recording_tokenize
    manager = OpenAIModelManager(prefix_cache_slots=4, max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            # 1) Trailing assistant with closed <think>...</think>\n -> post-thinking tool call (non-streaming + SSE)
            closed_messages = [
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "<think>\nPlan: call get_weather\n</think>\n"},
            ]
            captured_prompts.clear()
            r_closed = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": closed_messages,
                    "tools": tools,
                    "continue_final_message": True,
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            assert r_closed.status == 200
            assert captured_prompts[0].endswith(
                "<|im_start|>assistant\n<think>\nPlan: call get_weather\n</think>\n"
            )
            assert not captured_prompts[0].endswith("<|im_end|>\n")
            assert captured_prompts[0].count("<|im_start|>assistant\n") == 1
            d_closed = await r_closed.json()
            assert d_closed["choices"][0]["finish_reason"] == "tool_calls"
            assert "reasoning_content" not in d_closed["choices"][0]["message"]
            assert d_closed["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
            assert json.loads(d_closed["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {
                "city": "Paris",
                "days": 3,
            }

            # SSE streaming with closed <think>...</think>\n
            qwen4.set_scripted_ids([vocab[p] for p in tool_pieces] + [vocab["<|im_end|>"]])
            r_closed_sse = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": closed_messages,
                    "tools": tools,
                    "continue_final_message": True,
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "stream": True,
                },
            )
            assert r_closed_sse.status == 200
            raw_closed = await r_closed_sse.text()
            closed_lines = [ln for ln in raw_closed.splitlines() if ln.startswith("data: ")]
            assert closed_lines[-1] == "data: [DONE]"
            closed_chunks = [json.loads(ln[6:]) for ln in closed_lines[:-1]]
            assert all("reasoning_content" not in c["choices"][0]["delta"] for c in closed_chunks)
            closed_tcs = [
                tc for c in closed_chunks for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
            ]
            assert len(closed_tcs) == 1
            assert closed_tcs[0]["function"]["name"] == "get_weather"

            # 2) Trailing assistant with partial unclosed <think> via chat_template_kwargs -> finishes thinking then content
            partial_messages = [
                {"role": "user", "content": "Say hello"},
                {"role": "assistant", "content": "<think>\nStep 1:"},
            ]
            qwen4.set_scripted_ids(
                [vocab[p] for p in (" step", "</think>", "Hello", "!")] + [vocab["<|im_end|>"]]
            )
            captured_prompts.clear()
            r_partial = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": partial_messages,
                    "chat_template_kwargs": {"continue_final_message": True},
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
            )
            assert r_partial.status == 200
            assert captured_prompts[0].endswith("<|im_start|>assistant\n<think>\nStep 1:")
            d_partial = await r_partial.json()
            assert d_partial["choices"][0]["message"]["reasoning_content"] == " step"
            assert d_partial["choices"][0]["message"]["content"] == "Hello!"
            assert d_partial["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0

            # SSE streaming with partial unclosed <think> -> reasoning delta then content delta
            qwen4.set_scripted_ids(
                [vocab[p] for p in (" step", "</think>", "Hello", "!")] + [vocab["<|im_end|>"]]
            )
            r_partial_sse = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": partial_messages,
                    "extra_body": {"chat_template_kwargs": {"continue_final_message": True}},
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "stream": True,
                },
            )
            assert r_partial_sse.status == 200
            raw_p = await r_partial_sse.text()
            p_lines = [ln for ln in raw_p.splitlines() if ln.startswith("data: ")]
            assert p_lines[-1] == "data: [DONE]"
            p_chunks = [json.loads(ln[6:]) for ln in p_lines[:-1]]
            assert "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in p_chunks) == " step"
            assert "".join(c["choices"][0]["delta"].get("content", "") for c in p_chunks) == "Hello!"

            # 3) HTTP 400 validation errors
            bad_cases = [
                # Trailing user message with continue_final_message=True
                {
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Not an assistant"}],
                    "continue_final_message": True,
                },
                # Mutual exclusion (both top-level)
                {
                    "model": "tiny-qwen4",
                    "messages": closed_messages,
                    "continue_final_message": True,
                    "prefill_thinking": "Plan",
                },
                # Mutual exclusion across top-level + chat_template_kwargs (with empty string)
                {
                    "model": "tiny-qwen4",
                    "messages": closed_messages,
                    "continue_final_message": True,
                    "chat_template_kwargs": {"prefill_thinking": ""},
                },
                # Non-string prefill_thinking
                {
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "prefill_thinking": 42,
                },
                {
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "chat_template_kwargs": {"prefill_thinking": True},
                },
                # Non-bool continue_final_message
                {
                    "model": "tiny-qwen4",
                    "messages": closed_messages,
                    "continue_final_message": "yes",
                },
                # Non-object chat_template_kwargs
                {
                    "model": "tiny-qwen4",
                    "messages": [{"role": "user", "content": "Hi"}],
                    "chat_template_kwargs": "invalid",
                },
            ]
            for payload in bad_cases:
                r_bad = await client.post("/v1/chat/completions", json=payload)
                assert r_bad.status == 400, f"Expected 400 for payload={payload}"
                err = await r_bad.json()
                assert err["error"]["type"] == "invalid_request_error"
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_empty_thinking_reuses_post_decode_snapshot():
    clip, _, _ = _make_fake_qwen4_clip(["Hello", " world"])
    manager = OpenAIModelManager(prefix_cache_slots=4, max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    app = web.Application()
    OpenAIRoutes(manager=manager).register_routes(app)
    messages = [{"role": "user", "content": "Hi"}]
    request = {"model": "tiny-qwen4", "messages": messages, "temperature": 0, "prefill_thinking": ""}
    try:
        async with TestClient(TestServer(app)) as client:
            first = await client.post("/v1/chat/completions", json={**request, "reasoning": {"max_tokens": 10}})
            body = await first.json()
            assert body["choices"][0]["logprobs"] is None
            assert "constraint_telemetry" not in body
            messages.extend([body["choices"][0]["message"], {"role": "user", "content": "Again"}])
            second = await client.post("/v1/chat/completions", json={**request, "extra_body": {"thinking_max_tokens": 10}})
            usage = (await second.json())["usage"]
            assert usage["prompt_tokens_details"]["cached_tokens"] == body["usage"]["prompt_tokens"] + 2
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_content_logprobs_and_validation():
    clip, model, tok = _make_fake_qwen4_clip(["thinking", "</think>", "Hello", " world", "!"])
    manager = OpenAIModelManager(max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    app = web.Application()
    OpenAIRoutes(manager=manager).register_routes(app)
    url = "/v1/chat/completions"
    req = {
        "model": "tiny-qwen4", "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": True, "temperature": 0, "stop": "!",
    }
    options = {"logprobs": True, "top_logprobs": 5}
    try:
        async with TestClient(TestServer(app)) as client:
            invalid = [{"top_logprobs": 0}, {"logprobs": 1}, {"constrained_spans": {"rules": []}}]
            invalid.extend({**options, "top_logprobs": k} for k in (-1, 21, 2.5, True))
            for bad in invalid:
                assert (await client.post(url, json={**req, **bad})).status == 400

            resp = await client.post(url, json={**req, **options})
            choice = (await resp.json())["choices"][0]
            entries = choice["logprobs"]["content"]
            assert [e["token"] for e in entries] == ["Hello", " world"]
            raw = torch.full((256,), -10.0)
            raw[-1] = 5
            for entry in entries:
                tid = tok.get_vocab()[entry["token"]]
                raw[tid] = 20
                assert entry["logprob"] == pytest.approx(raw.log_softmax(0)[tid].item())
                raw[tid] = -10
                assert entry["bytes"] == list(entry["token"].encode())
                assert len(entry["top_logprobs"]) == 5
                assert entry["top_logprobs"][0] == {k: entry[k] for k in ("token", "logprob", "bytes")}

            model.set_scripted_ids(model._scripted_ids)
            resp = await client.post(url, json={**req, "extra_body": options, "stream": True})
            streamed = []
            async for line in resp.content:
                if line.startswith(b"data: {"):
                    chunk = json.loads(line[6:])["choices"][0]
                    if chunk["delta"].get("content"):
                        records = chunk["logprobs"]["content"]
                        assert "".join(e["token"] for e in records) == chunk["delta"]["content"]
                        streamed.extend(records)
            assert streamed == entries
    finally:
        manager.close()


def test_span_pooling_and_alternate_token_boundaries():
    clip, _, tok = _make_fake_qwen4_clip([])
    lower, canonical, other = [tok._add(p) for p in ("qwen", "Qwen", "other")]
    first = tok._add("Qw")
    rest = tok._add("en-Image.safetensors\n")
    manager = OpenAIModelManager()
    manager.attach_loaded_clip("tiny-qwen4", clip)
    try:
        rule = {"trigger": "name=", "allowed_values": ["Qwen-Image.safetensors"], "terminators": ["\n"]}
        spans = _ConstrainedSpans({**rule, "min_allowed_prob": 0.87})
        spans.advance("name=")
        logits = torch.full((1, 256), -torch.inf)
        logits[0, [lower, canonical, other]] = torch.tensor([0.85, 0.03, 0.12]).log()
        masked = manager._mask_span(spans, logits)
        assert masked.argmax().item() == canonical
        assert masked.exp().sum().item() == pytest.approx(0.88)
        assert not spans.telemetry["aborts"]
        for tid in (first, rest):
            alternate = torch.full_like(logits, -torch.inf)
            alternate[0, tid] = 0
            assert manager._mask_span(spans, alternate).argmax().item() == tid
            assert not spans.telemetry["aborts"]
            spans.advance(tok.decode([tid]))
        assert not spans.active

        spans = _ConstrainedSpans({**rule, "allowed_values": ["Qwen", "qwen"]})
        spans.advance("name=")
        assert manager._mask_span(spans, logits).exp().sum().item() == pytest.approx(0.88)
        spans = _ConstrainedSpans({**rule, "case_insensitive_pool": False})
        spans.advance("name=")
        assert torch.equal(manager._mask_span(spans, logits), logits)
        assert spans.telemetry["aborts"][0]["p_allowed"] == pytest.approx(0.03)
    finally:
        manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("on_abort", ["release", "stop"])
async def test_span_escape_and_unmasked_text(on_abort):
    clip, model, tok = _make_fake_qwen4_clip([])
    trigger = "<parameter=ckpt_name>\n"
    term = "</parameter>"
    missing = "flux2_klein_4b"
    allowed = "flux2_klein_9b"
    tok._add(allowed)
    pieces = [
        trigger, missing, "</think>", "Hello", trigger, allowed.upper(), term, missing,
        trigger, missing, term, "!", "<|im_end|>",
    ]
    model.set_scripted_ids([tok._add(p) for p in pieces])
    manager = OpenAIModelManager(max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    app = web.Application()
    OpenAIRoutes(manager=manager).register_routes(app)
    config = {
        "on_abort": on_abort,
        "rules": [{"name": "ckpt_name", "trigger": trigger, "allowed_values": [allowed], "terminators": [term]}],
    }
    try:
        async with TestClient(TestServer(app)) as client:
            resp = await client.post("/v1/chat/completions", json={
                "model": "tiny-qwen4", "messages": [{"role": "user", "content": "Choose"}],
                "temperature": 0, "enable_thinking": True, "extra_body": {"constrained_spans": config},
            })
            body = await resp.json()
            choice = body["choices"][0]
            assert choice["message"]["reasoning_content"] == trigger + missing
            expected = "Hello" + trigger + allowed + term + missing + trigger
            if on_abort == "release":
                expected += missing + term + "!"
            assert choice["message"]["content"] == expected
            assert choice["finish_reason"] == ("stop" if on_abort == "release" else "constraint_aborted")
            telemetry = body["constraint_telemetry"]
            assert telemetry["spans_entered"] == 2
            abort, = telemetry["aborts"]
            assert abort["rule"] == "ckpt_name" and abort["prefix"] == ""
            assert abort["p_allowed"] < abort["threshold"] == 0.05
            assert abort["top_rejected_tokens"][0]["token"] == missing
            assert abort["top_rejected_tokens"][0]["prob"] > 0.99

            model.set_scripted_ids(model._scripted_ids)
            resp = await client.post("/v1/chat/completions", json={
                "model": "tiny-qwen4", "messages": [{"role": "user", "content": "Choose"}],
                "temperature": 0, "enable_thinking": True, "constrained_spans": config,
                "logprobs": True, "stream": True, "stream_options": {"include_usage": False},
            })
            chunks = [json.loads(line[6:]) for line in (await resp.text()).splitlines() if line.startswith("data: {")]
            assert chunks[-1]["constraint_telemetry"] == telemetry
            assert chunks[-1]["choices"][0]["finish_reason"] == choice["finish_reason"]
            assert "".join(
                entry["token"] for chunk in chunks
                for entry in chunk["choices"][0].get("logprobs", {}).get("content", [])
            ) == expected
    finally:
        manager.close()


def test_prefix_cache_offloads_snapshots_to_cpu_under_aimdo(monkeypatch):
    import comfy.memory_management as cmm
    from api_server.routes.openai import HybridPrefixCache
    from comfy.text_encoders.llama import FixedKVCache

    class _KVWrap:
        def __init__(self, caches):
            self.caches = caches
            self.extra_caches = []

    kv = FixedKVCache.zeros(
        1, 2, 12, 4, torch.device("cpu"), torch.float32, FixedKVCache.shared(1, torch.device("cpu"))
    )
    kv.key[:, :, :8].fill_(1.5)
    kv.value[:, :, :8].fill_(2.5)
    kv.index = 8
    wrap = _KVWrap([kv])

    called = []
    orig_snap = HybridPrefixCache._snap_tensor

    def _spy_snap(t, *, offload_cpu):
        called.append(bool(offload_cpu))
        return orig_snap(t, offload_cpu=offload_cpu)

    monkeypatch.setattr(HybridPrefixCache, "_snap_tensor", staticmethod(_spy_snap))
    monkeypatch.setattr(cmm, "aimdo_enabled", True, raising=False)

    cache = HybridPrefixCache(max_slots=2)
    keys = tuple(range(8))
    cache.save(keys, wrap)
    assert called and all(called), f"Expected offload_cpu=True under aimdo_enabled, got {called}"

    snap = cache.lookup(keys + (99,))
    assert snap is not None and snap.seq_len == 8
    kv.key.zero_()
    kv.value.zero_()
    kv.index = 0
    restored_len, _ = cache.restore_into(snap, wrap)
    assert restored_len == 8
    assert torch.allclose(kv.key[:, :, :8], torch.full((1, 2, 8, 4), 1.5))
    assert torch.allclose(kv.value[:, :, :8], torch.full((1, 2, 8, 4), 2.5))


def test_ensure_model_loaded_preserves_dynamic_vram_model(monkeypatch):
    import comfy.model_management as mm

    clip, _model, _tok = _make_fake_qwen4_clip(["Hello"])
    manager = OpenAIModelManager(max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)

    class _FakeDynamicPatcher:
        model = None

        def is_dynamic(self):
            return True

    class _FakeLoaded:
        def __init__(self, model):
            self.model = model
            self.currently_used = False

        def model_offloaded_memory(self):
            return 8 * 1024**3  # Partially offloaded under DynamicVRAM

        def model_loaded_memory(self):
            return 10 * 1024**3  # Hot spine + CLOCK slabs resident

    patcher = _FakeDynamicPatcher()
    clip.patcher = patcher
    loaded_entry = _FakeLoaded(patcher)
    monkeypatch.setattr(mm, "current_loaded_models", [loaded_entry])

    load_calls = []
    monkeypatch.setattr(mm, "load_models_gpu", lambda models, **kw: load_calls.append(models))
    try:
        manager.ensure_model_loaded("tiny-qwen4")
        assert loaded_entry.currently_used is True
        assert load_calls == [], f"DynamicVRAM model should not be re-staged: {load_calls}"
    finally:
        manager.close()


def test_ensure_model_loaded_evicts_resident_diffusion_models_under_dynamic_vram(monkeypatch):
    import comfy.model_management as mm

    clip, _model, _tok = _make_fake_qwen4_clip(["Hello"])
    manager = OpenAIModelManager(max_batch_size=1)
    manager.attach_loaded_clip("tiny-qwen4", clip)

    class _FakePatcher:
        model = None

        def __init__(self, dynamic: bool):
            self._dynamic = dynamic

        def is_dynamic(self):
            return self._dynamic

    class _FakeDiffusionLoaded:
        def __init__(self):
            self.model = object()
            self.unloaded = 0

        def model_unload(self):
            self.unloaded += 1

        def model_offloaded_memory(self):
            return 0

        def model_loaded_memory(self):
            return 13 * 1024**3

    try:
        # 1) Under DynamicVRAM (is_dynamic() == True): resident diffusion model must be evicted + cache freed.
        dyn_patcher = _FakePatcher(dynamic=True)
        clip.patcher = dyn_patcher
        unet = _FakeDiffusionLoaded()
        loaded_list = [unet]
        monkeypatch.setattr(mm, "current_loaded_models", loaded_list)
        soft_clears = []
        load_calls = []
        monkeypatch.setattr(mm, "soft_empty_cache", lambda *a, **kw: soft_clears.append(1))
        monkeypatch.setattr(mm, "load_models_gpu", lambda models, **kw: load_calls.append(models))

        manager.ensure_model_loaded("tiny-qwen4")
        assert unet.unloaded == 1
        assert unet not in loaded_list
        assert len(soft_clears) == 1
        assert load_calls == [[dyn_patcher]]

        # 2) Non-DynamicVRAM (is_dynamic() == False, e.g. 96 GB co-resident): do not prematurely evict UNET.
        static_patcher = _FakePatcher(dynamic=False)
        clip.patcher = static_patcher
        unet2 = _FakeDiffusionLoaded()
        loaded_list2 = [unet2]
        monkeypatch.setattr(mm, "current_loaded_models", loaded_list2)
        soft_clears.clear()
        load_calls.clear()

        manager.ensure_model_loaded("tiny-qwen4")
        assert unet2.unloaded == 0
        assert unet2 in loaded_list2
        assert soft_clears == []
        assert load_calls == [[static_patcher]]
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_free_memory_preserves_cpu_prefix_cache_under_aimdo(monkeypatch):
    import comfy.memory_management as cmm

    tools = [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}]
    clip, qwen4, tok = _make_fake_qwen4_clip(["Hello", " world"])
    monkeypatch.setattr(cmm, "aimdo_enabled", True, raising=False)
    manager = OpenAIModelManager(prefix_cache_slots=4)
    manager.attach_loaded_clip("tiny-qwen4", clip)
    routes = OpenAIRoutes(manager=manager)
    app = web.Application()
    routes.register_routes(app)

    try:
        async with TestClient(TestServer(app)) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {"role": "system", "content": "System prompt preserved across diffusion renders."},
                        {"role": "user", "content": "Turn 1 before diffusion."},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r1.status == 200
            slots_before = manager.prefix_cache.stats()["slots_used"]
            roots_before = manager.prefix_cache.stats()["root_slots_used"]
            assert slots_before > 0 and roots_before == 1
            qwen4.model._whole_graph = {"graph": None, "signature": ("fake",)}

            # Simulate downstream diffusion render reclaiming VRAM via free_memory()
            mm.free_memory(1e30, torch.device("cpu"), keep_loaded=[])

            # GPU graphs & batched pool must be invalidated, while CPU-resident PrefixCache survives!
            assert qwen4.model._whole_graph is None
            assert qwen4.persist_cuda_graphs is False
            assert manager.prefix_cache.stats()["slots_used"] == slots_before
            assert manager.prefix_cache.stats()["root_slots_used"] == roots_before

            # Post-diffusion turn must hit the preserved CPU prefix cache (cached_tokens > 0)!
            vocab = tok.get_vocab()
            qwen4.set_scripted_ids([vocab["42"], vocab["<|im_end|>"]])
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "tiny-qwen4",
                    "messages": [
                        {"role": "system", "content": "System prompt preserved across diffusion renders."},
                        {"role": "user", "content": "Turn 2 right after diffusion."},
                    ],
                    "tools": tools,
                    "temperature": 0.0,
                    "max_tokens": 8,
                },
            )
            assert r2.status == 200
            d2 = await r2.json()
            assert d2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0

            # Switching/re-attaching model (clear_cpu_caches=True) still wipes CPU snapshots cleanly.
            manager.attach_loaded_clip("tiny-qwen4-b", clip)
            assert manager.prefix_cache.stats()["slots_used"] == 0
            assert manager.prefix_cache.stats()["root_slots_used"] == 0
    finally:
        manager.close()


def test_encode_image_cached_flushes_cuda_cache_under_aimdo(monkeypatch):
    import comfy.memory_management as cmm
    from api_server.routes.openai import LoadedImage

    clip, qwen4, _tok = _make_fake_qwen4_clip(["Hello"])
    manager = OpenAIModelManager(prefix_cache_slots=2)
    manager.attach_loaded_clip("tiny-qwen4", clip)

    class _FakeCudaDev:
        type = "cuda"

    class _FakeTensor:
        def __init__(self, dev_type="cuda"):
            self.device = SimpleNamespace(type=dev_type)
            self.dtype = torch.float32

        def detach(self):
            return self

        def to(self, *args, **kwargs):
            dev = kwargs.get("device", args[0] if args else self.device)
            dev_type = dev if isinstance(dev, str) else getattr(dev, "type", self.device.type)
            return _FakeTensor(dev_type)

    empty_calls = []
    monkeypatch.setattr(cmm, "aimdo_enabled", True, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append(1))
    monkeypatch.setattr(
        qwen4,
        "preprocess_embed",
        lambda embed, device: (_FakeTensor("cuda"), _FakeTensor("cuda")),
    )

    try:
        img = LoadedImage(tensor=torch.zeros((1, 16, 16, 3)), sha256="abc123")
        manager._encode_image_cached(img, _FakeCudaDev(), torch.float32)
        assert len(empty_calls) == 1
        assert manager.vision_cache["abc123"][0].device.type == "cpu"

        # Cache hit must not re-encode or flush CUDA cache again.
        manager._encode_image_cached(img, _FakeCudaDev(), torch.float32)
        assert len(empty_calls) == 1
    finally:
        manager.close()
