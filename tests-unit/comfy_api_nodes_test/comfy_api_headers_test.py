import asyncio
from types import SimpleNamespace

import pytest
import torch
from aiohttp import web
from multidict import CIMultiDict
from yarl import URL

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
from comfy_api.latest import io
from comfy_api_nodes.util._helpers import _drop_run_attribution_on_cross_origin_redirect, get_comfy_api_headers
from comfy_api_nodes.util.client import ApiEndpoint, sync_op_raw
from comfy_api_nodes.util.download_helpers import download_url_as_bytesio

PROMPT_ID = "11111111-1111-4111-8111-111111111111"
RUN_ATTRIBUTION = {"Comfy-Platform-Job-Id": "platform-job", "Comfy-Deployment-Id": "deployment"}


def _headers_sent_by_api_node(extra_data: dict) -> dict[str, str]:
    """Run an API node the way the executor does and return the headers it would send to comfy-api."""
    sent = []

    class ApiNode(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(node_id="TestApiNode", category="test", is_api_node=True)

        @classmethod
        def execute(cls):
            sent.append(get_comfy_api_headers(cls))
            return io.NodeOutput()

    inputs, _, v3_data = execution.get_input_data({}, ApiNode, "1", extra_data=extra_data)
    asyncio.run(execution._async_map_node_over_list(PROMPT_ID, "1", ApiNode, inputs, "execute", v3_data=v3_data))
    return sent[0]


def test_run_attribution_headers_are_added_to_the_existing_ones():
    extra_data = {"api_key_comfy_org": "key", "comfy_usage_source": "my-script"}
    baseline = _headers_sent_by_api_node(extra_data)
    assert baseline["Comfy-Job-Id"] == PROMPT_ID

    headers = _headers_sent_by_api_node(
        {**extra_data, "comfy_platform_job_id": "platform-job", "comfy_deployment_id": "deployment"}
    )

    assert headers == {**baseline, "Comfy-Platform-Job-Id": "platform-job", "Comfy-Deployment-Id": "deployment"}


@pytest.mark.parametrize("value", ["", None, 123, {"id": "x"}, "a\nb", "a\r\nb", "a\x00b", "a\tb", "a\x7fb", "日本", "x" * 65])
def test_run_attribution_headers_need_a_valid_header_value(value):
    headers = _headers_sent_by_api_node({"comfy_platform_job_id": value, "comfy_deployment_id": value})
    assert headers == _headers_sent_by_api_node({})
    assert "Comfy-Platform-Job-Id" not in headers
    assert "Comfy-Deployment-Id" not in headers
    assert headers["Comfy-Job-Id"] == PROMPT_ID


def test_run_attribution_headers_accept_values_up_to_64_characters():
    value = "x" * 64
    headers = _headers_sent_by_api_node({"comfy_platform_job_id": value, "comfy_deployment_id": value})
    assert headers == {**_headers_sent_by_api_node({}), "Comfy-Platform-Job-Id": value, "Comfy-Deployment-Id": value}
    assert headers["Comfy-Job-Id"] == PROMPT_ID


@pytest.mark.parametrize(("key", "header", "other_header"), [
    ("comfy_platform_job_id", "Comfy-Platform-Job-Id", "Comfy-Deployment-Id"),
    ("comfy_deployment_id", "Comfy-Deployment-Id", "Comfy-Platform-Job-Id"),
])
def test_run_attribution_headers_are_independent(key, header, other_header):
    headers = _headers_sent_by_api_node({key: "value"})
    assert headers[header] == "value"
    assert other_header not in headers


def test_legacy_node_receives_run_attribution_hidden_inputs():
    class LegacyNode:
        @classmethod
        def INPUT_TYPES(cls):
            return {"hidden": {"platform_job_id": "COMFY_PLATFORM_JOB_ID", "deployment_id": "COMFY_DEPLOYMENT_ID"}}

    extra_data = {"comfy_platform_job_id": "platform-job", "comfy_deployment_id": "deployment"}
    assert execution.get_input_data({}, LegacyNode, "1", extra_data=extra_data)[0] == {
        "platform_job_id": ["platform-job"], "deployment_id": ["deployment"],
    }
    assert execution.get_input_data({}, LegacyNode, "1")[0] == {"platform_job_id": [None], "deployment_id": [None]}


async def _start(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"


def _follow_comfy_api_redirect(monkeypatch, cross_origin: bool, send) -> tuple[object, list[tuple[str, dict]]]:
    """Have comfy-api redirect a relative request to an asset, same-origin or on a second server; return what each hop received."""
    node = type("FakeApiNode", (), {"hidden": SimpleNamespace(
        auth_token_comfy_org=None, api_key_comfy_org="key", comfy_usage_source=None, unique_id="1",
        comfy_platform_job_id="platform-job", comfy_deployment_id="deployment",
    )})
    received = []

    async def asset(request: web.Request) -> web.Response:
        received.append(("asset", dict(request.headers)))
        return web.json_response({"ok": True})

    async def main():
        asset_app = web.Application()
        asset_app.router.add_get("/asset", asset)
        asset_runner, asset_base = await _start(asset_app)
        target = f"{asset_base}/asset" if cross_origin else "/proxy/asset"

        async def redirect(request: web.Request) -> web.Response:
            received.append(("comfy-api", dict(request.headers)))
            raise web.HTTPFound(target)

        api_app = web.Application()
        api_app.router.add_get("/proxy/result", redirect)
        api_app.router.add_get("/proxy/asset", asset)
        api_runner, api_base = await _start(api_app)
        monkeypatch.setattr(args, "comfy_api_base", api_base)
        try:
            return await send(node)
        finally:
            await api_runner.cleanup()
            await asset_runner.cleanup()

    return asyncio.run(main()), received


async def _download(node):
    return (await download_url_as_bytesio("/proxy/result", cls=node)).getvalue()


async def _sync_op(node):
    return await sync_op_raw(node, ApiEndpoint("/proxy/result", "GET"), monitor_progress=False, max_retries=0, as_binary=True)


@pytest.mark.parametrize("send", [_download, _sync_op])
def test_cross_origin_redirect_drops_run_attribution_headers(monkeypatch, send):
    result, received = _follow_comfy_api_redirect(monkeypatch, True, send)
    assert result == b'{"ok": true}'
    (first_hop, first), (second_hop, second) = received
    assert (first_hop, second_hop) == ("comfy-api", "asset")
    assert RUN_ATTRIBUTION.items() <= first.items()
    assert "Comfy-Platform-Job-Id" not in second
    assert "Comfy-Deployment-Id" not in second
    assert second["Comfy-Usage-Source"] == first["Comfy-Usage-Source"]


@pytest.mark.parametrize("send", [_download, _sync_op])
def test_same_origin_redirect_keeps_run_attribution_headers(monkeypatch, send):
    result, received = _follow_comfy_api_redirect(monkeypatch, False, send)
    assert result == b'{"ok": true}'
    assert [hop for hop, _ in received] == ["comfy-api", "asset"]
    for _, headers in received:
        assert RUN_ATTRIBUTION.items() <= headers.items()


def test_relative_download_resolving_to_another_origin_drops_run_attribution_headers(monkeypatch):
    node = type("FakeApiNode", (), {"hidden": SimpleNamespace(
        auth_token_comfy_org=None, api_key_comfy_org="key", comfy_usage_source=None, unique_id="1",
        comfy_platform_job_id="platform-job", comfy_deployment_id="deployment",
    )})
    received = []

    async def asset(request: web.Request) -> web.Response:
        received.append((request.host, dict(request.headers)))
        return web.json_response({"ok": True})

    async def main():
        app_a, app_b = web.Application(), web.Application()
        app_a.router.add_get("/proxy/asset", asset)
        app_b.router.add_get("/asset", asset)
        runner_a, base_a = await _start(app_a)
        runner_b, base_b = await _start(app_b)
        monkeypatch.setattr(args, "comfy_api_base", base_a)
        try:
            other = (await download_url_as_bytesio("/" + base_b + "/asset", cls=node)).getvalue()
            same = (await download_url_as_bytesio("/proxy/asset", cls=node)).getvalue()
            return base_a, base_b, other, same
        finally:
            await runner_a.cleanup()
            await runner_b.cleanup()

    base_a, base_b, other, same = asyncio.run(main())
    assert other == same == b'{"ok": true}'
    (host_b, to_b), (host_a, to_a) = received
    assert (host_a, host_b) == (URL(base_a).raw_authority, URL(base_b).raw_authority)
    assert "Comfy-Platform-Job-Id" not in to_b
    assert "Comfy-Deployment-Id" not in to_b
    assert RUN_ATTRIBUTION.items() <= to_a.items()


@pytest.mark.parametrize("response_headers", [{}, {"Location": "http://[bad"}])
def test_redirect_without_a_usable_location_drops_run_attribution_headers(response_headers):
    headers = CIMultiDict({**RUN_ATTRIBUTION, "Comfy-Usage-Source": "my-script"})
    params = SimpleNamespace(url=URL("http://127.0.0.1:1/proxy/result"), headers=headers, response=SimpleNamespace(headers=CIMultiDict(response_headers)))
    asyncio.run(_drop_run_attribution_on_cross_origin_redirect(None, None, params))
    assert dict(headers) == {"Comfy-Usage-Source": "my-script"}
