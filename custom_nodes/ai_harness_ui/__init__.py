import asyncio
import ipaddress

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from server import PromptServer


WEB_DIRECTORY = "./web"
LITELLM_BASE_URL = "http://127.0.0.1:4000/v1"


def proxy_headers(request):
    key = request.headers.get("X-AI-Harness-Key")
    return {"Authorization": f"Bearer {key}"} if key else {}


def reject_nonlocal_request(request):
    try:
        remote = ipaddress.ip_address(request.remote)
    except (TypeError, ValueError):
        return web.json_response({"error": "AI Studio is available only from this machine"}, status=403)
    if not remote.is_loopback:
        return web.json_response({"error": "AI Studio is available only from this machine"}, status=403)
    return None


async def proxy_response(request, path, body=None):
    timeout = ClientTimeout(total=None, connect=5)
    try:
        async with ClientSession(timeout=timeout) as session:
            if body is None:
                response = await session.get(
                    f"{LITELLM_BASE_URL}/{path}",
                    headers=proxy_headers(request),
                )
            else:
                response = await session.post(
                    f"{LITELLM_BASE_URL}/{path}",
                    headers=proxy_headers(request),
                    json=body,
                )
            async with response:
                return web.Response(
                    body=await response.read(),
                    status=response.status,
                    headers={"Content-Type": response.headers.get("Content-Type", "application/json")},
                )
    except (ClientError, asyncio.TimeoutError):
        return web.json_response(
            {"error": "Cannot reach the local LiteLLM proxy at 127.0.0.1:4000"},
            status=502,
        )


async def get_models(request):
    rejection = reject_nonlocal_request(request)
    if rejection:
        return rejection
    return await proxy_response(request, "models")


async def post_chat_completion(request):
    rejection = reject_nonlocal_request(request)
    if rejection:
        return rejection

    try:
        body = await request.json()
    except ValueError:
        return web.json_response({"error": "Expected a JSON request body"}, status=400)

    if (
        not isinstance(body, dict)
        or not isinstance(body.get("model"), str)
        or not isinstance(body.get("messages"), list)
        or body.get("stream") is True
    ):
        return web.json_response(
            {"error": "Expected model and messages; streaming is not supported"},
            status=400,
        )

    return await proxy_response(request, "chat/completions", body)


PromptServer.instance.routes.get("/ai_harness/models")(get_models)
PromptServer.instance.routes.post("/ai_harness/chat/completions")(post_chat_completion)
