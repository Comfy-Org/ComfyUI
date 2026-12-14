import asyncio
import copy
import json
import threading
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors
import torch
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
import folder_paths
import nodes
import comfy.model_management
from app import chat
from app.assets.database.models import Base
from app.assets.services import asset_management, ingest
from app.model_state import state_path
from comfy.model_state import METADATA_KEY, ModelState
from comfy.text_encoders.token_stream import report_generated_tokens
from comfy_api.latest import InputImpl, Types
from comfy_extras.nodes_chat import Chat, ChatInput, save_media
from comfy_extras.nodes_string import RegexExtract
from comfy_extras.nodes_textgen import TextGenerateV2
from server import PromptServer


class Server:
    def __init__(self):
        self.client_id = None
        self.sockets_metadata = {}
        self.events = []
        self.asset_manager = SimpleNamespace(enabled=False)
        self.prompt_queue = SimpleNamespace(get_current_queue_volatile=lambda: ([], []))

    def send_sync(self, event, data, sid=None):
        self.events.append((event, data, sid))

    def send_progress_text(self, text, node_id, sid=None):
        self.send_sync("progress_text", {"nodeId": node_id, "text": text}, sid)


class Clip:
    def __init__(self, reply="hello"):
        self.reply = reply
        self.turns = []

    def tokenize(self, text, **kwargs):
        self.prompt = text
        return {"test": [[(1, 1.0)]]}

    def generate(self, tokens, state, **kwargs):
        assert "chat history" not in state.metadata
        turn = state.metadata.get("turn", 0) + 1
        self.turns.append(turn)
        state.metadata.update(turn=turn, pending=[self.reply])
        state.tensors["counter"] = torch.tensor([turn])
        report_generated_tokens([self.reply])
        return [self.reply]

    def decode(self, ids, **kwargs):
        return ids[0] if ids and isinstance(ids[0], str) else ""


class Loader:
    clip = None
    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def load(self):
        return (self.clip,)


class Media:
    calls = []
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING", {"forceInput": True})}}

    def render(self, prompt):
        self.calls.append(prompt)
        image = torch.zeros(2 if prompt == "batch blue" else 1, 8, 8, 3)
        channel = {"red": 0, "green": 1, "batch blue": 2}.get(prompt)
        if channel is not None:
            image[..., channel] = 1
        return (image,)


class VideoMedia(Media):
    RETURN_TYPES = ("VIDEO",)

    def render(self, prompt):
        self.calls.append(prompt)
        video = InputImpl.VideoFromComponents(Types.VideoComponents(
            images=torch.zeros(2, 8, 8, 3), frame_rate=Fraction(2),
        ))
        return (video,)


class UnusedMedia:
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "render"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def render(self):
        raise AssertionError("An unused media tag must not run its branch")


@pytest.fixture
def server(monkeypatch, tmp_path):
    fake = Server()
    monkeypatch.setattr(PromptServer, "instance", fake, raising=False)
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))
    monkeypatch.setattr(folder_paths, "temp_directory", str(tmp_path / "temp"))
    (tmp_path / "temp").mkdir()
    for node in (ChatInput, Chat, RegexExtract, TextGenerateV2):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, node.GET_SCHEMA().node_id, node)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestLoader", Loader)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestMedia", Media)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestVideoMedia", VideoMedia)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "TestUnusedMedia", UnusedMedia)
    Media.calls = []
    yield fake
    assert not chat.waiters


def prompt(media=False):
    result = {
        "1": {"class_type": "TestLoader", "inputs": {}},
        "2": {"class_type": "ChatInput", "inputs": {}},
        "3": {"class_type": "TextGenerateV2", "inputs": {
            "clip": ["1", 0], "prompt": ["2", 0], "model_state": ["2", 1],
            "max_length": 64, "thinking": False, "sampling_mode": "off", "mtp": "off",
        }},
        "4": {"class_type": "Chat", "inputs": {
            "text": ["3", 0], "model_state": ["3", 2], "filename": "test", "user_message": ["2", 0],
        }},
    }
    if media:
        result["5"] = {"class_type": "RegexExtract", "inputs": {
            "string": ["3", 0], "regex_pattern": r"<image>(.*?)</image>", "mode": "All Groups",
            "case_insensitive": False, "multiline": False, "dotall": True, "group_index": 1,
        }}
        result["6"] = {"class_type": "TestMedia", "inputs": {"prompt": ["5", 1]}}
        result["4"]["inputs"]["media.media0"] = ["6", 0]
    return result


async def wait_for(condition):
    for _ in range(2000):
        value = condition()
        if value:
            return value
        await asyncio.sleep(.01)
    raise TimeoutError


async def routes(test):
    app = web.Application()
    table = web.RouteTableDef()
    chat.add_routes(table)
    app.add_routes(table)
    async with TestClient(TestServer(app)) as client:
        await test(client)


async def run_turn(server, client, graph, prompt_id, text, executor=None):
    valid, error, outputs, _ = await execution.validate_prompt(prompt_id, graph, None)
    assert valid, error
    executor = executor or execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
    thread = threading.Thread(target=executor.execute, args=(copy.deepcopy(graph), prompt_id, {"client_id": "rattus"}, outputs))
    thread.start()
    waiter = await wait_for(lambda: next((data for event, data, _ in server.events
                                         if event == "chat.waiting" and data["prompt_id"] == prompt_id), None))
    body = {key: waiter[key] for key in ("prompt_id", "request_id")}
    body.update(client_id="rattus", text=text)
    assert await (await client.get("/chat/waiting", params={"client_id": "other"})).json() == []
    assert (await client.post("/chat/input", json={**body, "client_id": "other"})).status == 403
    assert (await client.post("/chat/input", json={**body, "prompt_id": "other"})).status == 409
    assert (await client.post("/chat/input", json=body)).status == 200
    await asyncio.to_thread(thread.join, 20)
    assert not thread.is_alive() and executor.success, executor.status_messages
    assert (await client.post("/chat/input", json=body)).status == 404
    return executor


def test_native_generation_saves_two_turns_and_streams_before_terminal_output(server):
    Loader.clip = Clip()

    async def test(client):
        executor = await run_turn(server, client, prompt(), "first", "hello")
        await run_turn(server, client, prompt(), "second", "remember me", executor)
    asyncio.run(routes(test))
    state = ModelState.open(state_path("test"))
    assert state.metadata["turn"] == 2 and state.tensors["counter"].item() == 2
    assert Loader.clip.turns == [1, 2]
    history = chat.read_chat_history("test")
    assert [(m["kind"], m["text"]) for m in history] == [
        ("user", "hello"), ("assistant", "hello"), ("user", "remember me"), ("assistant", "hello"),
    ]
    with safetensors.safe_open(state_path("test"), "pt") as file:
        assert json.loads(file.metadata()[METADATA_KEY])["chat history"] == history
    preview = next(i for i, (event, data, _) in enumerate(server.events)
                   if event == "progress_text" and data["nodeId"] == "3" and data["text"] == "hello")
    final = next(i for i, (event, data, _) in enumerate(server.events)
                 if event == "chat.output" and data["kind"] == "assistant")
    assert preview < final
    assert all(sid == "rattus" for event, _, sid in server.events if event.startswith("chat."))


def test_history_only_state_does_not_initialize_inference(server):
    earlier = [{"message_id": "earlier", "kind": "user", "text": "previous message"}]
    ModelState(metadata={"chat history": earlier}).save(state_path("test"))
    Loader.clip = Clip()
    asyncio.run(routes(lambda client: run_turn(server, client, prompt(), "new", "hello")))
    assert Loader.clip.turns == [1]
    assert chat.read_chat_history("test")[0] == earlier[0]


def test_history_reads_only_header_and_accepts_older_states(server, monkeypatch):
    history = [{"message_id": "saved", "kind": "assistant", "text": "Saved conversation"}]
    ModelState(tensors={"cache": torch.zeros(4)}, metadata={"chat history": history}).save(state_path("test"))
    ModelState(metadata={}).save(state_path("older"))

    def no_load(*args, **kwargs):
        raise AssertionError("History must not load KV tensors")
    monkeypatch.setattr(ModelState, "open", no_load)

    async def test(client):
        response = await client.get("/chat/history", params={"filename": "test"})
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["X-Comfy-Assets-Enabled"] == "false"
        assert await response.json() == history
        updated = history + [{"message_id": "new", "kind": "user", "text": "A later turn"}]
        ModelState(metadata={"chat history": updated}).save(state_path("test"))
        assert await (await client.get("/chat/history", params={"filename": "test"})).json() == updated
        assert await (await client.get("/chat/history", params={"filename": "older"})).json() == []
        assert await (await client.get("/chat/history", params={"filename": "missing"})).json() == []
        assert (await client.get("/chat/history", params={"filename": "../../escape"})).status == 400
        assert (await client.get("/chat/history")).status == 400
    asyncio.run(routes(test))


@pytest.mark.parametrize("reply,expected", [
    ("no picture", []),
    ("😀 <image>cat\nportrait</image> and <image>cat</image>", ["cat\nportrait", "cat"]),
])
def test_inline_media_uses_native_extract_list_and_skips_text_only_turns(server, tmp_path, reply, expected):
    Loader.clip = Clip(reply)
    asyncio.run(routes(lambda client: run_turn(server, client, prompt(media=True), "media", "hi")))
    assert Media.calls == expected
    message = next(data for event, data, _ in server.events if event == "chat.output" and data["kind"] == "assistant")
    assert len(message["replacements"]) == len(expected)
    for item, text in zip(message["replacements"], expected):
        assert reply[item["start"]:item["end"]] == f"<image>{text}</image>"
        assert (tmp_path / "temp" / item["items"][0]["filename"]).is_file()


def test_media_serialization(server, tmp_path):
    image = torch.zeros(1, 8, 8, 3)
    audio = {"waveform": torch.zeros(1, 1, 800), "sample_rate": 8000}
    video = InputImpl.VideoFromComponents(Types.VideoComponents(images=image.repeat(2, 1, 1, 1), frame_rate=Fraction(2)))
    for value, kind in ((image, "image"), (audio, "audio"), (video, "video")):
        item, = save_media(value)
        assert item["kind"] == kind and item["type"] == "temp"
        assert (tmp_path / "temp" / item["filename"]).stat().st_size > 0


def test_video_serialization_creates_its_temp_directory(server, tmp_path):
    (tmp_path / "temp").rmdir()
    video = InputImpl.VideoFromComponents(Types.VideoComponents(
        images=torch.zeros(2, 8, 8, 3), frame_rate=Fraction(2),
    ))
    item, = save_media(video)
    assert (tmp_path / "temp" / item["filename"]).stat().st_size > 0


def test_tagged_branches_reconstruct_interleaved_media_and_keep_batches(server, tmp_path):
    reply = "😀 <image2>green</image2> then <video1>clip</video1> then <image1>red</image1> and <image2>batch blue</image2>"
    Loader.clip = Clip(reply)
    graph = prompt()
    for extractor, producer, tag, node_type in (
        ("5", "6", "image1", "TestMedia"),
        ("7", "8", "image2", "TestMedia"),
        ("9", "10", "video1", "TestVideoMedia"),
    ):
        graph[extractor] = {"class_type": "RegexExtract", "inputs": {
            "string": ["3", 0], "regex_pattern": f"<{tag}>(.*?)</{tag}>", "mode": "All Groups",
            "case_insensitive": False, "multiline": False, "dotall": True, "group_index": 1,
        }}
        graph[producer] = {"class_type": node_type, "inputs": {"prompt": [extractor, 1]}}
    graph["11"] = {"class_type": "TestUnusedMedia", "inputs": {}}
    graph["4"]["inputs"].update({
        "media.media2": ["8", 0], "media.media0": ["10", 0],
        "media.media3": ["11", 0], "media.media1": ["6", 0],
        "media_tags": json.dumps({"media0": "video1", "media1": "image1", "media2": "image2", "media3": "audio1"}),
    })
    asyncio.run(routes(lambda client: run_turn(server, client, graph, "tagged", "hi")))
    message = next(data for event, data, _ in server.events if event == "chat.output" and data["kind"] == "assistant")
    replacements = message["replacements"]
    assert [reply[item["start"]:item["end"]] for item in replacements] == [
        "<image2>green</image2>", "<video1>clip</video1>", "<image1>red</image1>", "<image2>batch blue</image2>",
    ]
    assert [item["items"][0]["kind"] for item in replacements] == ["image", "video", "image", "image"]
    assert len(replacements[-1]["items"]) == 2
    for index, expected in ((0, (0, 255, 0)), (2, (255, 0, 0)), (3, (0, 0, 255))):
        for item in replacements[index]["items"]:
            with Image.open(tmp_path / "temp" / item["filename"]) as image:
                assert image.getpixel((0, 0)) == expected
    assert (tmp_path / "temp" / replacements[1]["items"][0]["filename"]).stat().st_size > 0
    assert chat.read_chat_history("test")[-1]["media_tags"] == ["video1", "image1", "image2", "audio1"]


def test_saved_chat_media_uses_assets_hashes(server, monkeypatch, tmp_path):
    server.asset_manager.enabled = True
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path / "output"))
    engine = create_engine(f"sqlite:///{tmp_path / 'assets.db'}")
    Base.metadata.create_all(engine)

    @contextmanager
    def session():
        with Session(engine) as value:
            yield value

    monkeypatch.setattr(ingest, "create_session", session)
    monkeypatch.setattr(asset_management, "create_session", session)
    Loader.clip = Clip("😀 <image>cat</image> and <image>dog</image>")
    asyncio.run(routes(lambda client: run_turn(server, client, prompt(media=True), "media", "hi")))
    history = chat.read_chat_history("test")
    saved = history[-1]
    assert len(saved["replacements"]) == 2
    hashes = [item["items"][0]["filename"] for item in saved["replacements"]]
    assert all(value.startswith("blake3:") for value in hashes)
    # The two identical images share persistent content, not their temporary files.
    assert hashes[0] == hashes[1]
    for value in hashes:
        resolved = asset_management.resolve_hash_to_path(value)
        assert Path(resolved.abs_path).is_relative_to(tmp_path / "output")
        assert Path(resolved.abs_path).is_file()
    assert not list((tmp_path / "temp").glob("*.png"))
    assert (tmp_path / "temp").is_dir()
    assert all(item["items"][0]["type"] == "output" for item in saved["replacements"])
    with safetensors.safe_open(state_path("test"), "pt") as file:
        assert json.loads(file.metadata()[METADATA_KEY])["chat history"][-1] == saved
    engine.dispose()


def test_chat_files_list_and_create_without_overwriting_states(server, monkeypatch):
    ModelState(metadata={}).save(state_path("chat-002"))
    ModelState(metadata={}).save(state_path("folder/other"))
    original = Path(state_path("chat-002")).read_bytes()

    def no_load(*args, **kwargs):
        raise AssertionError("Listing chats must not load state tensors")
    monkeypatch.setattr(ModelState, "open", no_load)

    async def test(client):
        response = await client.get("/chat/files")
        assert response.headers["Cache-Control"] == "no-store"
        assert await response.json() == ["chat-002", "folder/other"]
        response = await client.post("/chat/files", json={"filename": "chat-003"})
        assert response.status == 201
        assert await response.json() == {"filename": "chat-003"}
        assert chat.read_chat_history("chat-003") == []
        assert await (await client.get("/chat/files")).json() == ["chat-002", "chat-003", "folder/other"]
        assert (await client.post("/chat/files", json={"filename": "chat-002.safetensors"})).status == 409
        assert Path(state_path("chat-002")).read_bytes() == original
        for body in ({}, {"filename": ""}, {"filename": 1}, {"filename": "../../escape"}):
            assert (await client.post("/chat/files", json=body)).status == 400
        assert (await client.post("/chat/files", data="not json")).status == 400
    asyncio.run(routes(test))


def test_reset_clears_only_selected_state_and_next_turn_starts_fresh(server):
    Loader.clip = Clip()
    path = Path(state_path("test"))
    other = Path(state_path("other"))

    async def test(client):
        executor = await run_turn(server, client, prompt(), "first", "hello")
        other.write_bytes(b"keep")
        assert (await client.post("/chat/reset", json={"filename": "test"})).status == 200
        assert not path.exists() and other.read_bytes() == b"keep"
        assert await (await client.get("/chat/history", params={"filename": "test"})).json() == []
        await run_turn(server, client, prompt(), "second", "again", executor)
    asyncio.run(routes(test))
    assert Loader.clip.turns == [1, 1]
    assert [m["text"] for m in chat.read_chat_history("test")] == ["again", "hello"]


@pytest.mark.parametrize("queued", [False, True])
@pytest.mark.parametrize("kind", ["Chat", "SaveModelState"])
def test_reset_rejects_running_and_queued_writes(server, queued, kind):
    item = (0, "active", {"4": {"class_type": kind, "inputs": {"filename": "test"}}}, {}, ["4"])
    server.prompt_queue.get_current_queue_volatile = lambda: ([], [item]) if queued else ([item], [])

    async def test(client):
        assert (await client.post("/chat/reset", json={"filename": "test.safetensors"})).status == 409
        assert (await client.post("/chat/reset", json={"filename": "other"})).status == 200
    asyncio.run(routes(test))


def test_invalid_routes_and_history(server):
    ModelState(metadata={"chat history": "bad"}).save(state_path("test"))

    async def test(client):
        for route in ("input", "reset"):
            for body in ("not json", "[]", '{"filename": 3}'):
                assert (await client.post(f"/chat/{route}", data=body)).status == 400
        assert (await client.get("/chat/waiting")).status == 400
        assert (await client.get("/chat/history", params={"filename": "test"})).status == 400
        assert (await client.post("/chat/reset", json={"filename": "../../escape"})).status == 400
    asyncio.run(routes(test))


def test_interrupt_waiting_turn_cleans_up(server):
    Loader.clip = Clip()

    async def test(client):
        graph = prompt()
        _, _, outputs, _ = await execution.validate_prompt("stop", graph, None)
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        thread = threading.Thread(target=executor.execute, args=(graph, "stop", {"client_id": "rattus"}, outputs))
        thread.start()
        await wait_for(lambda: bool(chat.waiters))
        comfy.model_management.interrupt_current_processing(True)
        await asyncio.to_thread(thread.join, 20)
        assert not thread.is_alive() and not executor.success
        assert not chat.waiters and not Loader.clip.turns
    asyncio.run(routes(test))
