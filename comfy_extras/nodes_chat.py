import json
import os
import re
import uuid

import torch
from typing_extensions import override

import folder_paths
from app import chat
from comfy.model_state import ModelState
from comfy_api.input import VideoInput
from comfy_api.latest import ComfyExtension, io, ui
from comfy_api.latest._util import VideoCodec, VideoContainer
from comfy_execution.utils import get_executing_context
from server import PromptServer


def save_media(value):
    prefix = "chat_" + uuid.uuid4().hex
    if isinstance(value, torch.Tensor):
        kind = "image"
        files = ui.ImageSaveHelper.save_images(value, prefix, io.FolderType.temp, cls=None)
    elif isinstance(value, dict) and "waveform" in value:
        kind = "audio"
        files = ui.AudioSaveHelper.save_audio(value, prefix, io.FolderType.temp, cls=None)
    elif isinstance(value, VideoInput):
        kind = "video"
        filename = prefix + ".mp4"
        os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
        value.save_to(os.path.join(folder_paths.get_temp_directory(), filename), format=VideoContainer.MP4, codec=VideoCodec.H264)
        files = [ui.SavedResult(filename, "", io.FolderType.temp)]
    else:
        raise ValueError("Chat media inputs require IMAGE, AUDIO or VIDEO")
    return chat.store_media(files, kind)


def media_routes(media_tags):
    tags = json.loads(media_tags[0]) if media_tags else {}
    if not isinstance(tags, dict) or any(not isinstance(tag, str) for tag in tags.values()):
        raise ValueError("Chat media_tags must map media socket names to tag names")
    names = "|".join(re.escape(tag) for tag in dict.fromkeys(tags.values()) if tag)
    pattern = re.compile(r"<((?:image|video|audio)\d*" + ("|" + names if names else "") + r")>.*?</\1>", re.DOTALL)
    return tags, pattern


class ChatInput(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ChatInput", display_name="Chat Input", category="text/chat",
            is_experimental=True,
            outputs=[io.String.Output(display_name="text"), io.ModelState.Output(display_name="model_state")],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
            description="Receives one message from Chat and loads its saved model state.",
        )

    @classmethod
    async def execute(cls):
        dynprompt = cls.hidden.dynprompt
        matches = []
        for chat_id in dynprompt.all_node_ids():
            node = dynprompt.get_node(chat_id)
            if node["class_type"] != "Chat":
                continue
            link = node["inputs"].get("text")
            if not isinstance(link, list):
                continue
            generator = dynprompt.get_node(link[0])
            if generator["inputs"].get("prompt") == [cls.hidden.unique_id, 0]:
                matches.append((chat_id, node["inputs"], link[0]))
        if len(matches) != 1:
            raise ValueError("Connect Chat Input to Generate Text.prompt, and Generate Text.text to one Chat")
        chat_id, inputs, generator_id = matches[0]
        filename = inputs["filename"]
        text = await chat.wait_for_input(
            get_executing_context().prompt_id, dynprompt.get_display_node_id(chat_id),
            dynprompt.get_display_node_id(cls.hidden.unique_id), dynprompt.get_display_node_id(generator_id), filename,
        )
        state = ModelState.open(chat.state_path(filename), create="never") if filename else ModelState()
        # Display metadata must not make an empty inference state look initialized.
        state.metadata.pop("chat history", None)
        state.metadata.pop("user_metadata", None)
        return io.NodeOutput(text, state)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")


class Chat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Chat", display_name="Chat", category="text/chat", is_output_node=True, is_input_list=True,
            is_experimental=True,
            inputs=[
                io.String.Input("text", force_input=True),
                io.String.Input("filename", default="", socketless=True),
                io.String.Input("filename_prefix", default="chat/chat-001", optional=True, socketless=True),
                io.ModelState.Input("model_state", optional=True),
                io.String.Input("user_message", force_input=True, optional=True),
                io.Autogrow.Input("media", optional=True, template=io.Autogrow.TemplatePrefix(
                    io.AnyType.Input("media", lazy=True), prefix="media", min=0, max=100)),
                io.String.Input("media_tags", default="{}", optional=True, socketless=True,
                                tooltip='Maps media sockets to tag names, for example {"media0":"image2","media1":"image1"}. Unassigned sockets use <image>.'),
                io.String.Input("metadata", default="{}", optional=True, socketless=True),
            ],
            hidden=[io.Hidden.unique_id],
            description="Chat transcript, inline media and model-state saving. One workflow run is one turn.",
        )

    @classmethod
    def check_lazy_status(cls, text, media=None, media_tags=None, **kwargs):
        tags, pattern = media_routes(media_tags)
        needed = {match.group(1) for value in text for match in pattern.finditer(value)}
        # V3 wraps an empty Autogrow as ({}, "media") during lazy evaluation.
        if not needed or isinstance(media, tuple):
            return []
        return [key for name, (value, key) in (media or {}).items()
                if (tags.get(name) or "image") in needed and (value is None or all(item is None for item in value))]

    @classmethod
    async def execute(cls, text, filename, model_state=None, user_message=None, media=None, media_tags=None, filename_prefix=("chat/chat-001",), metadata=("{}",)):
        if model_state:
            user_metadata = json.loads(metadata[0])
            if not isinstance(user_metadata, dict):
                raise ValueError("Model state metadata must be a JSON object")
        tags, pattern = media_routes(media_tags)
        values = {}
        for name, items in (media or {}).items():
            if items is not None:
                values.setdefault(tags.get(name) or "image", []).extend(item for item in items if item is not None)
        values = {tag: iter(items) for tag, items in values.items()}
        prompt_id = get_executing_context().prompt_id
        node_id = cls.hidden.unique_id
        messages = []
        for index, value in enumerate(text):
            replacements = []
            for match in pattern.finditer(value):
                tag = match.group(1)
                results = values.get(tag)
                item = next(results, None) if results is not None else None
                if item is None:
                    raise ValueError(f"Connect one media result assigned to <{tag}> for each <{tag}> request")
                replacements.append({"start": match.start(), "end": match.end(), "items": save_media(item)})
            messages.append({"prompt_id": prompt_id, "node_id": node_id,
                              "message_id": f"{prompt_id}:{node_id}:assistant:{index}", "kind": "assistant",
                              "text": value, "replacements": replacements})
            if tags:
                messages[-1]["media_tags"] = list(dict.fromkeys(tag for tag in tags.values() if tag))
        files = []
        if model_state:
            state = model_state[-1]
            history = chat.read_chat_history(filename[0])
            if user_message is not None:
                history.extend({"message_id": f"{prompt_id}:{node_id}:user", "kind": "user", "text": value}
                               for value in user_message)
            for message in messages:
                saved = {key: message[key] for key in ("message_id", "kind", "text")}
                if "media_tags" in message:
                    saved["media_tags"] = message["media_tags"]
                if PromptServer.instance.asset_manager.enabled:
                    saved["replacements"] = message["replacements"]
                history.append(saved)
            state.metadata["chat history"] = history
            state.metadata["user_metadata"] = user_metadata
            directory, prefix, counter, subfolder, _ = folder_paths.get_save_image_path(
                filename_prefix[0], folder_paths.get_output_directory())
            while True:
                name = f"{prefix}_{counter:05}_.safetensors"
                path = os.path.join(directory, name)
                try:
                    with open(path, "xb"):
                        pass
                    break
                except FileExistsError:
                    counter += 1
            try:
                await state.save_async(path)
            except Exception:
                os.unlink(path)
                raise
            result = ui.SavedResult(name, subfolder, io.FolderType.output)
            result["metadata"] = user_metadata
            files.append(result)
        for message in messages:
            chat.send_chat_output(message)
        return io.NodeOutput(ui={"chat": messages, "files": files})


class ChatExtension(ComfyExtension):
    @override
    async def on_load(self):
        chat.add_routes(PromptServer.instance.routes)

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ChatInput, Chat]


async def comfy_entrypoint() -> ChatExtension:
    return ChatExtension()
