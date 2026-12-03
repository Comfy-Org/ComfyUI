import os
import re
import uuid

import torch
from typing_extensions import override

import folder_paths
from app import chat
from app.model_state import state_path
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


class ChatInput(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ChatInput", display_name="Chat Input", category="text/chat",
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
        state_path(filename)
        text = await chat.wait_for_input(
            get_executing_context().prompt_id, dynprompt.get_display_node_id(chat_id),
            dynprompt.get_display_node_id(cls.hidden.unique_id), dynprompt.get_display_node_id(generator_id), filename,
        )
        state = ModelState.open(state_path(filename))
        # Display metadata must not make an empty inference state look initialized.
        state.metadata.pop("chat history", None)
        return io.NodeOutput(text, state)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")


class Chat(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="Chat", display_name="Chat", category="text/chat", is_output_node=True, is_input_list=True,
            inputs=[
                io.String.Input("text", force_input=True),
                io.String.Input("filename", default="chat-001", socketless=True),
                io.ModelState.Input("model_state", optional=True),
                io.String.Input("user_message", force_input=True, optional=True),
                io.Autogrow.Input("media", optional=True, template=io.Autogrow.TemplatePrefix(
                    io.AnyType.Input("media", lazy=True), prefix="media", min=0, max=100)),
            ],
            hidden=[io.Hidden.unique_id],
            description="Chat transcript, inline media and model-state saving. One workflow run is one turn.",
        )

    @classmethod
    def check_lazy_status(cls, text, media=None, **kwargs):
        if not any(re.search(r"<image>.*?</image>", value, re.DOTALL) for value in text):
            return []
        return [key for value, key in (media or {}).values() if value is None or all(item is None for item in value)]

    @classmethod
    async def execute(cls, text, filename, model_state=None, user_message=None, media=None):
        path = state_path(filename[0])
        values = iter(item for items in (media or {}).values() if items is not None for item in items if item is not None)
        prompt_id = get_executing_context().prompt_id
        node_id = cls.hidden.unique_id
        messages = []
        for index, value in enumerate(text):
            replacements = []
            for match in re.finditer(r"<image>.*?</image>", value, re.DOTALL):
                item = next(values, None)
                if item is None:
                    raise ValueError("Connect one media result to Chat for each <image> request")
                replacements.append({"start": match.start(), "end": match.end(), "items": save_media(item)})
            messages.append({"prompt_id": prompt_id, "node_id": node_id,
                             "message_id": f"{prompt_id}:{node_id}:assistant:{index}", "kind": "assistant",
                             "text": value, "replacements": replacements})
        if model_state:
            state = model_state[-1]
            history = chat.read_chat_history(filename[0])
            if user_message is not None:
                history.extend({"message_id": f"{prompt_id}:{node_id}:user", "kind": "user", "text": value}
                               for value in user_message)
            for message in messages:
                saved = {key: message[key] for key in ("message_id", "kind", "text")}
                if PromptServer.instance.asset_manager.enabled:
                    saved["replacements"] = message["replacements"]
                history.append(saved)
            state.metadata["chat history"] = history
            await state.save_async(path)
        for message in messages:
            chat.send_chat_output(message)
        return io.NodeOutput(ui={"chat": messages})


class ChatExtension(ComfyExtension):
    @override
    async def on_load(self):
        chat.add_routes(PromptServer.instance.routes)

    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [ChatInput, Chat]


async def comfy_entrypoint() -> ChatExtension:
    return ChatExtension()
