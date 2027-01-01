"""publish_loop runs next to the http server in asyncio.gather, so an exception that leaves it stops ComfyUI."""
import asyncio

import numpy as np
import pytest
from PIL import Image

from comfy.cli_args import args

args.cpu = True
import server  # noqa: E402
from protocol import BinaryEventTypes  # noqa: E402

BAD_MESSAGES = {
    "numpy value in node ui": ("executed", {"output": {"score": [np.float32(0.5)]}}),
    "numpy value in progress": ("progress", {"value": np.int64(3), "max": 10}),
    "RGBA preview as JPEG": (BinaryEventTypes.UNENCODED_PREVIEW_IMAGE, ("JPEG", Image.new("RGBA", (8, 8)), None)),
    "preview scaled to zero height": (BinaryEventTypes.UNENCODED_PREVIEW_IMAGE, ("JPEG", Image.new("RGB", (4096, 2)), 512)),
}


class FakeSocket:
    def __init__(self):
        self.received = []

    async def send_json(self, message):
        server.web.json_response(message)
        self.received.append(message["type"])

    async def send_bytes(self, message):
        self.received.append("bytes")


@pytest.mark.parametrize("message", BAD_MESSAGES.values(), ids=BAD_MESSAGES.keys())
def test_message_that_cannot_be_sent_does_not_end_the_loop(message):
    async def run():
        prompt_server = server.PromptServer.__new__(server.PromptServer)
        socket = FakeSocket()
        prompt_server.sockets = {"client": socket}
        prompt_server.messages = asyncio.Queue()
        prompt_server.messages.put_nowait((*message, "client"))
        prompt_server.messages.put_nowait(("status", {"queue_remaining": 0}, "client"))

        loop_task = asyncio.create_task(prompt_server.publish_loop())
        await asyncio.sleep(0.05)
        assert not loop_task.done(), loop_task.exception()
        loop_task.cancel()
        return socket.received

    assert asyncio.run(run()) == ["status"]
