import asyncio
import json
from types import SimpleNamespace

import pytest
from aiohttp import web

from app.app_settings import AppSettings


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_path, slow_value", [
    ("/settings", {"slow": 1}),
    ("/settings/{id}", 1),
])
async def test_overlapping_settings_updates_preserve_both_changes(tmp_path, slow_path, slow_value):
    settings_file = tmp_path / "comfy.settings.json"
    settings_file.write_text('{"existing": true}', encoding="utf-8")
    user_manager = SimpleNamespace(get_request_user_filepath=lambda request, name: tmp_path / name)
    routes = web.RouteTableDef()
    AppSettings(user_manager).add_routes(routes)
    handlers = {route.path: route.handler for route in routes if route.method == "POST"}

    reading_body = asyncio.Event()
    finish_body = asyncio.Event()

    async def slow_body():
        reading_body.set()
        await finish_body.wait()
        return slow_value

    async def fast_body():
        return {"fast": 2}

    slow_request = SimpleNamespace(match_info={"id": "slow"}, json=slow_body)
    slow_save = asyncio.create_task(handlers[slow_path](slow_request))
    try:
        await asyncio.wait_for(reading_body.wait(), timeout=5)
        fast_response = await handlers["/settings"](SimpleNamespace(json=fast_body))
    finally:
        finish_body.set()
        slow_response = await slow_save

    assert fast_response.status == slow_response.status == 200
    assert json.loads(settings_file.read_text(encoding="utf-8")) == {"existing": True, "fast": 2, "slow": 1}
