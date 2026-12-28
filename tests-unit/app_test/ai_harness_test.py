import asyncio
import importlib.util
import sys
import types
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer


def load_ai_harness(monkeypatch):
    routes = web.RouteTableDef()
    server_module = types.ModuleType("server")
    server_module.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=routes)
    )
    monkeypatch.setitem(sys.modules, "server", server_module)

    extension_path = (
        Path(__file__).resolve().parents[2]
        / "custom_nodes"
        / "ai_harness_ui"
        / "__init__.py"
    )
    spec = importlib.util.spec_from_file_location("ai_harness_test_module", extension_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, routes


def test_local_litellm_routes_forward_auth_and_chat(monkeypatch):
    module, routes = load_ai_harness(monkeypatch)

    async def run():
        received = {}
        upstream = web.Application()

        async def models(request):
            received["models_auth"] = request.headers.get("Authorization")
            return web.json_response({"data": [{"id": "gemma-local"}]})

        async def completion(request):
            received["completion_auth"] = request.headers.get("Authorization")
            received["completion_body"] = await request.json()
            return web.json_response({
                "choices": [{"message": {"role": "assistant", "content": "Hello"}}]
            })

        upstream.router.add_get("/v1/models", models)
        upstream.router.add_post("/v1/chat/completions", completion)
        upstream_client = TestClient(TestServer(upstream))
        app = web.Application()
        app.add_routes(list(routes))
        app_client = TestClient(TestServer(app))

        async with upstream_client, app_client:
            module.LITELLM_BASE_URL = str(upstream_client.make_url("/v1")).rstrip("/")
            headers = {"X-AI-Harness-Key": "local-test-key"}

            model_response = await app_client.get("/ai_harness/models", headers=headers)
            assert model_response.status == 200
            assert await model_response.json() == {"data": [{"id": "gemma-local"}]}

            payload = {"model": "gemma-local", "messages": [{"role": "user", "content": "Hi"}]}
            chat_response = await app_client.post(
                "/ai_harness/chat/completions",
                headers=headers,
                json=payload,
            )
            assert chat_response.status == 200
            assert received["models_auth"] == "Bearer local-test-key"
            assert received["completion_auth"] == "Bearer local-test-key"
            assert received["completion_body"] == payload

            invalid_response = await app_client.post(
                "/ai_harness/chat/completions",
                json={"model": "gemma-local"},
            )
            assert invalid_response.status == 400

    asyncio.run(run())


def test_local_litellm_routes_reject_remote_clients(monkeypatch):
    module, _ = load_ai_harness(monkeypatch)
    rejection = module.reject_nonlocal_request(types.SimpleNamespace(remote="192.0.2.1"))
    assert rejection.status == 403
