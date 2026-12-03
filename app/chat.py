import asyncio
import json
import os
import tempfile
import threading
import uuid

from aiohttp import web
import safetensors

import comfy.model_management
import folder_paths
from app.database.db import dependencies_available
from app.model_state import state_path
from comfy.model_state import METADATA_KEY
from server import PromptServer

if dependencies_available():
    from app.assets.services.ingest import upload_from_temp_path


def store_media(files, kind):
    if not PromptServer.instance.asset_manager.enabled:
        return [dict(file, kind=kind) for file in files]
    items = []
    for file in files:
        directory = tempfile.mkdtemp(prefix="chat_", dir=folder_paths.get_temp_directory())
        path = os.path.join(directory, file["filename"])
        os.replace(os.path.join(folder_paths.get_temp_directory(), file["subfolder"], file["filename"]), path)
        result = upload_from_temp_path(
            path,
            name=file["filename"], tags=["output", "chat"], client_filename=file["filename"],
        )
        items.append({"kind": kind, "filename": result.asset.hash, "subfolder": "", "type": "output"})
    return items


class Waiter:
    def __init__(self, prompt_id, client_id, node_id, input_node_id, generator_node_id, filename):
        self.payload = {"prompt_id": prompt_id, "request_id": uuid.uuid4().hex, "node_id": node_id,
                        "input_node_id": input_node_id, "generator_node_id": generator_node_id,
                        "filename": filename, "history": read_chat_history(filename),
                        "assets_enabled": PromptServer.instance.asset_manager.enabled}
        self.client_id = client_id
        self.text = None
        self.answered = threading.Event()


# Input runs on the execution thread; HTTP replies arrive on the server thread.
waiters = {}
waiters_lock = threading.Lock()


def read_chat_history(filename):
    try:
        with safetensors.safe_open(state_path(filename), "pt") as file:
            metadata = file.metadata() or {}
    except FileNotFoundError:
        return []
    if METADATA_KEY not in metadata:
        raise ValueError(f"Not a model state file: {filename}")
    history = json.loads(metadata[METADATA_KEY]).get("chat history", [])
    if not isinstance(history, list) or any(
        not isinstance(message, dict) or message.get("kind") not in ("user", "assistant")
        or not isinstance(message.get("text"), str) or not isinstance(message.get("message_id"), str)
        for message in history
    ):
        raise ValueError(f"Invalid chat history in model state: {filename}")
    return history


def send_chat_output(data):
    server = PromptServer.instance
    if server.client_id is not None:
        server.send_sync("chat.output", data, server.client_id)


async def wait_for_input(prompt_id, node_id, input_node_id, generator_node_id, filename):
    server = PromptServer.instance
    if server.client_id is None:
        raise ValueError("Chat Input needs a prompt queued with a client_id")
    waiter = Waiter(prompt_id, server.client_id, node_id, input_node_id, generator_node_id, filename)
    request_id = waiter.payload["request_id"]
    with waiters_lock:
        waiters[request_id] = waiter
    try:
        server.send_sync("chat.waiting", dict(waiter.payload), waiter.client_id)
        server.send_progress_text("waiting for user chat input", input_node_id, waiter.client_id)
        while not waiter.answered.is_set():
            comfy.model_management.throw_exception_if_processing_interrupted()
            await asyncio.sleep(0.05)
        return waiter.text
    finally:
        with waiters_lock:
            del waiters[request_id]
        server.send_sync("chat.input_closed", {"prompt_id": prompt_id, "request_id": request_id,
                                              "node_id": node_id}, waiter.client_id)
        server.send_progress_text("", input_node_id, waiter.client_id)


async def post_chat_input(request):
    try:
        body = await request.json()
    except ValueError:
        body = None
    keys = ("prompt_id", "request_id", "client_id", "text")
    if not isinstance(body, dict) or any(not isinstance(body.get(key), str) for key in keys):
        return web.json_response({"error": "expected JSON strings prompt_id, request_id, client_id and text"}, status=400)
    with waiters_lock:
        waiter = waiters.get(body["request_id"])
        if waiter is None:
            return web.json_response({"error": "no chat input is waiting for this request_id"}, status=404)
        if waiter.client_id != body["client_id"]:
            return web.json_response({"error": "this chat input belongs to another client"}, status=403)
        if waiter.payload["prompt_id"] != body["prompt_id"]:
            return web.json_response({"error": "this chat input belongs to another prompt"}, status=409)
        if waiter.answered.is_set():
            return web.json_response({"error": "this chat input was already answered"}, status=409)
        waiter.text = body["text"]
        PromptServer.instance.send_sync("chat.output", {
            "prompt_id": body["prompt_id"], "node_id": waiter.payload["node_id"],
            "message_id": f'{body["prompt_id"]}:{waiter.payload["node_id"]}:user',
            "kind": "user", "text": body["text"], "replacements": [],
        }, waiter.client_id)
        waiter.answered.set()
    return web.json_response({"request_id": body["request_id"]})


async def get_chat_waiting(request):
    client_id = request.query.get("client_id")
    if not client_id:
        return web.json_response({"error": "client_id is required"}, status=400)
    with waiters_lock:
        waiting = [dict(w.payload) for w in waiters.values() if w.client_id == client_id and not w.answered.is_set()]
    return web.json_response(waiting)


async def get_chat_history(request):
    filename = request.query.get("filename")
    if filename is None:
        return web.json_response({"error": "filename is required"}, status=400)
    try:
        history = read_chat_history(filename)
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    return web.json_response(history, headers={
        "Cache-Control": "no-store",
        "X-Comfy-Assets-Enabled": str(PromptServer.instance.asset_manager.enabled).lower(),
    })


async def get_chat_files(request):
    directory = os.path.join(folder_paths.models_dir, "model_states")
    files = []
    for root, _, names in os.walk(directory):
        for name in names:
            path = os.path.join(root, name)
            if name.endswith(".safetensors") and folder_paths.is_within_directory(directory, path):
                files.append(os.path.relpath(path, directory).replace(os.sep, "/").removesuffix(".safetensors"))
    return web.json_response(sorted(files), headers={"Cache-Control": "no-store"})


async def create_chat(request):
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("filename"), str) or not body["filename"].strip():
        return web.json_response({"error": "expected a nonempty JSON string filename"}, status=400)
    try:
        path = state_path(body["filename"])
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    try:
        with open(path, "xb") as file:
            file.write(safetensors.serialize({}, metadata={METADATA_KEY: json.dumps({"chat history": []})}))
    except FileExistsError:
        return web.json_response({"error": "A model state with this filename already exists"}, status=409)
    return web.json_response({"filename": body["filename"]}, status=201)


async def reset_chat(request):
    try:
        body = await request.json()
    except ValueError:
        body = None
    if not isinstance(body, dict) or not isinstance(body.get("filename"), str):
        return web.json_response({"error": "expected a JSON string filename"}, status=400)
    try:
        path = state_path(body["filename"])
    except ValueError as error:
        return web.json_response({"error": str(error)}, status=400)
    running, queued = PromptServer.instance.prompt_queue.get_current_queue_volatile()
    for item in running + queued:
        for node in item[2].values():
            if node["class_type"] not in ("Chat", "SaveModelState"):
                continue
            filename = node["inputs"].get("filename")
            # A connected filename is not known until execution.
            if isinstance(filename, list):
                return web.json_response({"error": "Finish or stop model-state writes before resetting"}, status=409)
            if not isinstance(filename, str):
                continue
            try:
                active_path = state_path(filename)
            except ValueError:
                continue
            if active_path == path:
                return web.json_response({"error": "Finish or stop this chat turn before resetting"}, status=409)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    return web.json_response({"filename": body["filename"]})


def add_routes(routes):
    routes.post("/chat/input")(post_chat_input)
    routes.get("/chat/waiting")(get_chat_waiting)
    routes.get("/chat/history")(get_chat_history)
    routes.get("/chat/files")(get_chat_files)
    routes.post("/chat/files")(create_chat)
    routes.post("/chat/reset")(reset_chat)
