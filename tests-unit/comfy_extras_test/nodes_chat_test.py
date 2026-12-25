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
from comfy.model_state import METADATA_KEY, ModelState
from comfy.text_encoders.token_stream import report_generated_tokens
from comfy_api.latest import InputImpl, Types
from comfy_extras.nodes_chat import Chat, ChatInput, save_media
from comfy_extras.nodes_model_state import OpenModelState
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
        assert "user_metadata" not in state.metadata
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
    monkeypatch.setattr(folder_paths, "output_directory", str(tmp_path / "output"))
    monkeypatch.setattr(folder_paths, "input_directory", str(tmp_path / "input"))
    (tmp_path / "temp").mkdir()
    for node in (ChatInput, Chat, OpenModelState, RegexExtract, TextGenerateV2):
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
            "text": ["3", 0], "model_state": ["3", 2], "filename": "",
            "filename_prefix": "chat/test",
            "user_message": ["2", 0],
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


def snapshot_prompt():
    return {
        "1": {"class_type": "OpenModelState", "inputs": {"filename": "test", "mode": "create state"}},
        "4": {"class_type": "Chat", "inputs": {
            "text": "saved reply", "filename": "", "filename_prefix": "chat/test", "model_state": ["1", 0],
        }},
    }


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
    task = asyncio.create_task(asyncio.to_thread(executor.execute, copy.deepcopy(graph), prompt_id, {"client_id": "rattus"}, outputs))
    waiter = await wait_for(lambda: next((data for event, data, _ in server.events
                                         if event == "chat.waiting" and data["prompt_id"] == prompt_id), None))
    body = {key: waiter[key] for key in ("prompt_id", "request_id")}
    body.update(client_id="rattus", text=text)
    assert await (await client.get("/chat/waiting", params={"client_id": "other"})).json() == []
    assert (await client.post("/chat/input", json={**body, "client_id": "other"})).status == 403
    assert (await client.post("/chat/input", json={**body, "prompt_id": "other"})).status == 409
    assert (await client.post("/chat/input", json=body)).status == 200
    run = await asyncio.wait_for(task, 20)
    assert run.success, run.status_messages
    assert (await client.post("/chat/input", json=body)).status == 404
    saved = run.history_result["outputs"]["4"]["files"][0]
    graph["4"]["inputs"]["filename"] = f'{saved["subfolder"]}/{saved["filename"]} [output]'
    return executor


def saved_filename(server, prompt_id=None):
    outputs = [data["output"]["files"][0] for event, data, _ in server.events
               if event == "executed" and "files" in data["output"]
               and (prompt_id is None or data["prompt_id"] == prompt_id)]
    saved = outputs[-1]
    return f'{saved["subfolder"]}/{saved["filename"]} [output]'


def initial_state(metadata, tensors=None):
    directory = Path(folder_paths.get_output_directory())
    filename = f"initial-{len(list(directory.glob('initial-*.safetensors')))}.safetensors [output]"
    path = Path(chat.state_path(filename))
    path.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(ModelState(tensors=tensors, metadata=metadata).save_async(str(path)))
    return filename


@pytest.mark.parametrize("filename_prefix", ["chat/test", None])
def test_native_generation_saves_two_turns_and_streams_before_terminal_output(server, filename_prefix):
    Loader.clip = Clip()
    graph = prompt()
    if filename_prefix is None:
        del graph["4"]["inputs"]["filename_prefix"]
    expected_prefix = filename_prefix or "chat/chat-001"

    async def test(client):
        executor = await run_turn(server, client, graph, "first", "hello")
        await run_turn(server, client, graph, "second", "remember me", executor)
    asyncio.run(routes(test))
    filename = saved_filename(server)
    state = ModelState.open(chat.state_path(filename))
    assert state.metadata["turn"] == 2 and state.tensors["counter"].item() == 2
    assert state.metadata["user_metadata"] == {}
    assert Loader.clip.turns == [1, 2]
    history = chat.read_chat_history(filename)
    assert [(m["kind"], m["text"]) for m in history] == [
        ("user", "hello"), ("assistant", "hello"), ("user", "remember me"), ("assistant", "hello"),
    ]
    with safetensors.safe_open(chat.state_path(filename), "pt") as file:
        assert json.loads(file.metadata()[METADATA_KEY])["chat history"] == history
    first = saved_filename(server, "first")
    assert first == f"{expected_prefix}_00001_.safetensors [output]"
    assert filename == f"{expected_prefix}_00002_.safetensors [output]"
    assert len(chat.read_chat_history(first)) == 2
    preview = next(i for i, (event, data, _) in enumerate(server.events)
                   if event == "progress_text" and data["nodeId"] == "3" and data["text"] == "hello")
    final = next(i for i, (event, data, _) in enumerate(server.events)
                 if event == "chat.output" and data["kind"] == "assistant")
    assert preview < final
    assert all(sid == "rattus" for event, _, sid in server.events if event.startswith("chat."))


def test_history_only_state_does_not_initialize_inference(server):
    earlier = [{"message_id": "earlier", "kind": "user", "text": "previous message"}]
    graph = prompt()
    graph["4"]["inputs"]["filename"] = initial_state({
        "chat history": earlier, "user_metadata": {"conversation_name": "test", "message_index": 7},
    })
    Loader.clip = Clip()
    asyncio.run(routes(lambda client: run_turn(server, client, graph, "new", "hello")))
    assert Loader.clip.turns == [1]
    assert chat.read_chat_history(saved_filename(server))[0] == earlier[0]


@pytest.mark.parametrize("filename", ["legacy", "legacy.safetensors"])
def test_loading_legacy_model_state_names_preserves_extension_handling(server, filename):
    Loader.clip = Clip()
    path = chat.state_path("legacy")
    asyncio.run(ModelState(metadata={"turn": 4}, tensors={"counter": torch.tensor([4])}).save_async(path))
    graph = prompt()
    graph["4"]["inputs"]["filename"] = filename
    asyncio.run(routes(lambda client: run_turn(server, client, graph, "legacy", "continue")))
    assert Loader.clip.turns == [5]


def test_overlapping_saves_reserve_different_numbered_files(server, monkeypatch):
    original = comfy.model_state._save_tensors
    writers = threading.Barrier(2, timeout=5)

    def save(tensors, path, metadata):
        writers.wait()
        original(tensors, path, metadata)
    monkeypatch.setattr(comfy.model_state, "_save_tensors", save)
    graph = snapshot_prompt()
    graph["5"] = copy.deepcopy(graph["4"])
    graph["5"]["inputs"]["text"] = "another reply"

    async def test():
        valid, error, outputs, _ = await execution.validate_prompt("overlap", graph, None)
        assert valid, error
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        run = await asyncio.to_thread(executor.execute, graph, "overlap", {"client_id": "rattus"}, outputs)
        assert run.success, run.status_messages
        saved = [run.history_result["outputs"][node]["files"][0] for node in ("4", "5")]
        assert {item["filename"] for item in saved} == {"test_00001_.safetensors", "test_00002_.safetensors"}
        assert [chat.read_chat_history(f'chat/{item["filename"]} [output]')[0]["text"] for item in saved] == [
            "saved reply", "another reply",
        ]
    asyncio.run(test())


def test_failed_save_removes_reservation_and_returns_no_saved_file(server, monkeypatch, tmp_path):
    def fail(*args):
        raise OSError("disk full")
    monkeypatch.setattr(comfy.model_state, "_save_tensors", fail)
    graph = snapshot_prompt()

    async def test():
        valid, error, outputs, _ = await execution.validate_prompt("failure", graph, None)
        assert valid, error
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        run = await asyncio.to_thread(executor.execute, graph, "failure", {"client_id": "rattus"}, outputs)
        assert not run.success
        assert "disk full" in str(run.status_messages)
        assert not any(data["output"].get("files") for event, data, _ in server.events if event == "executed")
        assert not list((tmp_path / "output").rglob("*.safetensors"))
    asyncio.run(test())


@pytest.mark.parametrize("symlink", [False, True])
def test_save_prefix_cannot_escape_output_directory(server, tmp_path, symlink):
    prefix = "../escape"
    if symlink:
        output = tmp_path / "output"
        output.mkdir()
        (output / "link").symlink_to(tmp_path, target_is_directory=True)
        prefix = "link/escape"
    graph = snapshot_prompt()
    graph["4"]["inputs"]["filename_prefix"] = prefix

    async def test():
        valid, error, outputs, _ = await execution.validate_prompt("escape", graph, None)
        assert valid, error
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        run = await asyncio.to_thread(executor.execute, graph, "escape", {"client_id": "rattus"}, outputs)
        assert not run.success
        assert "outside the output folder" in str(run.status_messages)
        assert not list(tmp_path.glob("escape*.safetensors"))
    asyncio.run(test())


@pytest.mark.parametrize("filename,expected_error", [
    ("missing.safetensors [output]", "FileNotFoundError"),
    ("../../escape.safetensors [output]", "Invalid file path"),
])
def test_missing_snapshot_does_not_silently_start_a_new_conversation(server, tmp_path, filename, expected_error):
    Loader.clip = Clip()
    graph = prompt()
    graph["4"]["inputs"]["filename"] = filename

    async def test():
        valid, error, outputs, _ = await execution.validate_prompt("missing", graph, None)
        assert valid, error
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        run = await asyncio.to_thread(executor.execute, graph, "missing", {"client_id": "rattus"}, outputs)
        assert not run.success
        assert expected_error in str(run.status_messages)
        assert not list((tmp_path / "output").rglob("*.safetensors"))
    asyncio.run(test())


def test_chat_without_model_state_remains_display_only(server, tmp_path):
    async def test():
        graph = {"4": {"class_type": "Chat", "inputs": {
            "text": "display only", "filename": "missing.safetensors [output]", "filename_prefix": "ignored",
        }}}
        valid, error, outputs, _ = await execution.validate_prompt("display", graph, None)
        assert valid, error
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        run = await asyncio.to_thread(executor.execute, graph, "display", {"client_id": "rattus"}, outputs)
        assert run.success, run.status_messages
        assert run.history_result["outputs"]["4"]["files"] == []
        assert run.history_result["outputs"]["4"]["chat"][0]["text"] == "display only"
        assert not list((tmp_path / "output").rglob("*.safetensors"))
    asyncio.run(test())


def test_two_runs_from_one_snapshot_create_independent_branches(server):
    Loader.clip = Clip()
    graph = prompt()

    async def test(client):
        executor = await run_turn(server, client, graph, "parent", "start")
        left = copy.deepcopy(graph)
        right = copy.deepcopy(graph)
        parent = graph["4"]["inputs"]["filename"]
        original = Path(chat.state_path(parent)).read_bytes()
        await run_turn(server, client, left, "left", "left branch", executor)
        await run_turn(server, client, right, "right", "right branch", executor)
        assert Path(chat.state_path(parent)).read_bytes() == original
        assert left["4"]["inputs"]["filename"] != right["4"]["inputs"]["filename"]

    asyncio.run(routes(test))
    left, right = saved_filename(server, "left"), saved_filename(server, "right")
    assert [m["text"] for m in chat.read_chat_history(left)] == ["start", "hello", "left branch", "hello"]
    assert [m["text"] for m in chat.read_chat_history(right)] == ["start", "hello", "right branch", "hello"]
    assert left == "chat/test_00002_.safetensors [output]"
    assert right == "chat/test_00003_.safetensors [output]"


def test_history_reads_only_header_and_accepts_older_states(server, monkeypatch):
    history = [{"message_id": "saved", "kind": "assistant", "text": "Saved conversation"}]
    filename = initial_state({"chat history": history}, {"cache": torch.zeros(4)})
    older = initial_state({})

    def no_load(*args, **kwargs):
        raise AssertionError("History must not load KV tensors")
    monkeypatch.setattr(ModelState, "open", no_load)

    async def test(client):
        response = await client.get("/chat/history", params={"filename": filename})
        assert response.headers["Cache-Control"] == "no-store"
        assert response.headers["X-Comfy-Assets-Enabled"] == "false"
        assert await response.json() == history
        assert await (await client.get("/chat/history", params={"filename": older})).json() == []
        assert await (await client.get("/chat/history", params={"filename": ""})).json() == []
        assert (await client.get("/chat/history", params={"filename": "missing"})).status == 400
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
    assert chat.read_chat_history(saved_filename(server))[-1]["media_tags"] == ["video1", "image1", "image2", "audio1"]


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
    filename = saved_filename(server)
    history = chat.read_chat_history(filename)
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
    with safetensors.safe_open(chat.state_path(filename), "pt") as file:
        assert json.loads(file.metadata()[METADATA_KEY])["chat history"][-1] == saved
    engine.dispose()


def test_chat_files_list_all_model_states_and_opaque_metadata_without_loading_tensors(server, monkeypatch, tmp_path):
    metadata = {"conversation_name": [], "message_index": -123, "custom": {"value": True}}
    filename = initial_state({"user_metadata": metadata})
    original = Path(chat.state_path(filename)).read_bytes()
    for directory, name in (("input", "uploaded.safetensors"), ("models/model_states", "saved.safetensors")):
        path = tmp_path / directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        asyncio.run(ModelState().save_async(str(path)))
    safetensors.torch.save_file({}, str(tmp_path / "output" / "unrelated.safetensors"))
    for index, value in enumerate(("not json", "[]")):
        safetensors.torch.save_file({}, str(tmp_path / "output" / f"invalid-{index}.safetensors"),
                                    metadata={METADATA_KEY: value})
    (tmp_path / "output" / "reserved_00001_.safetensors").touch()

    def no_load(*args, **kwargs):
        raise AssertionError("Listing chats must not load state tensors")
    monkeypatch.setattr(ModelState, "open", no_load)

    async def test(client):
        response = await client.get("/chat/files")
        assert response.headers["Cache-Control"] == "no-store"
        assert await response.json() == [
            [filename, metadata], ["saved.safetensors", {}], ["uploaded.safetensors [input]", {}],
        ]
        assert Path(chat.state_path(filename)).read_bytes() == original
        assert (await client.post("/chat/files", json={})).status == 405
        assert (await client.post("/chat/reset", json={})).status == 404
    asyncio.run(routes(test))


def test_chat_metadata_round_trips_without_interpreting_or_incrementing_fields(server):
    Loader.clip = Clip()
    graph = prompt()
    metadata = {"conversation_name": "Trip 🌸 / %year%", "message_index": 37, "custom": {"values": [1, True, None]}}
    graph["4"]["inputs"]["metadata"] = json.dumps(metadata)
    graph["4"]["inputs"]["filename_prefix"] = "unrelated/snapshot"

    async def test(client):
        executor = await run_turn(server, client, graph, "first", "hello")
        first = saved_filename(server)
        first_bytes = Path(chat.state_path(first)).read_bytes()
        await run_turn(server, client, graph, "second", "continue", executor)
        second = saved_filename(server)
        assert first != second
        assert Path(chat.state_path(first)).read_bytes() == first_bytes
        for filename in (first, second):
            with safetensors.safe_open(chat.state_path(filename), "pt") as file:
                assert json.loads(file.metadata()[METADATA_KEY])["user_metadata"] == metadata
        outputs = [data["output"]["files"][0] for event, data, _ in server.events if event == "executed"]
        assert [saved["metadata"] for saved in outputs] == [metadata, metadata]
        assert await (await client.get("/chat/files")).json() == [[first, metadata], [second, metadata]]
    asyncio.run(routes(test))


@pytest.mark.parametrize("metadata", ["not json", "[]"])
def test_invalid_metadata_does_not_write_a_snapshot(server, tmp_path, metadata):
    graph = snapshot_prompt()
    graph["4"]["inputs"]["metadata"] = metadata

    async def test():
        valid, error, outputs, _ = await execution.validate_prompt("invalid-metadata", graph, None)
        assert valid, error
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        run = await asyncio.to_thread(executor.execute, graph, "invalid-metadata", {"client_id": "rattus"}, outputs)
        assert not run.success
        assert not list((tmp_path / "output").rglob("*.safetensors"))
    asyncio.run(test())


def test_clearing_selected_file_starts_fresh_and_preserves_previous_state(server):
    Loader.clip = Clip()
    graph = prompt()

    async def test(client):
        executor = await run_turn(server, client, graph, "first", "hello")
        previous = graph["4"]["inputs"]["filename"]
        original = Path(chat.state_path(previous)).read_bytes()
        graph["4"]["inputs"]["filename"] = ""
        await run_turn(server, client, graph, "second", "again", executor)
        assert Path(chat.state_path(previous)).read_bytes() == original
    asyncio.run(routes(test))
    assert Loader.clip.turns == [1, 1]
    assert [m["text"] for m in chat.read_chat_history(saved_filename(server))] == ["again", "hello"]


def test_invalid_routes_and_history(server):
    filename = initial_state({"chat history": "bad"})

    async def test(client):
        for body in ("not json", "[]", '{"filename": 3}'):
            assert (await client.post("/chat/input", data=body)).status == 400
        assert (await client.get("/chat/waiting")).status == 400
        assert (await client.get("/chat/history", params={"filename": filename})).status == 400
    asyncio.run(routes(test))


def test_interrupt_waiting_turn_cleans_up(server):
    Loader.clip = Clip()

    async def test(client):
        graph = prompt()
        _, _, outputs, _ = await execution.validate_prompt("stop", graph, None)
        executor = execution.PromptExecutor(server, cache_type=False, cache_args={"ram": 0, "ram_inactive": 0})
        task = asyncio.create_task(asyncio.to_thread(executor.execute, graph, "stop", {"client_id": "rattus"}, outputs))
        await wait_for(lambda: bool(chat.waiters))
        comfy.model_management.interrupt_current_processing(True)
        run = await asyncio.wait_for(task, 20)
        assert not run.success
        assert not chat.waiters and not Loader.clip.turns
    asyncio.run(routes(test))
