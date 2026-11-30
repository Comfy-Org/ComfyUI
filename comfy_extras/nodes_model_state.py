import os

from typing_extensions import override

import comfy.model_state
import folder_paths
from comfy_api.latest import ComfyExtension, io


def state_path(filename):
    directory = os.path.join(folder_paths.models_dir, "model_states")
    if not filename.endswith(".safetensors"):
        filename += ".safetensors"
    path = os.path.abspath(os.path.join(directory, filename))
    if not folder_paths.is_within_directory(directory, path):
        raise ValueError(f"Model state files must be inside models/model_states: {filename!r}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


class OpenModelState(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="OpenModelState",
            display_name="Load or Create Model State",
            category="model_state",
            search_aliases=["KV cache", "conversation", "resume"],
            description="Loads a model state from models/model_states, or starts a new state. Save Model State writes the file.",
            inputs=[
                io.String.Input("filename", default="ComfyUI"),
                io.Combo.Input("mode", options=["load state", "create state"], default="load state", tooltip="load state continues an existing state or starts empty if missing. create state always starts empty; saving replaces the existing file."),
            ],
            outputs=[io.ModelState.Output(display_name="model_state")],
        )

    @classmethod
    def fingerprint_inputs(cls, filename, mode):
        create = {"load state": "if_missing", "create state": "always"}[mode]
        if create == "always":
            return float("NaN")
        path = state_path(filename)
        return comfy.model_state.ModelState.fingerprint(path)

    @classmethod
    def execute(cls, filename, mode) -> io.NodeOutput:
        create = {"load state": "if_missing", "create state": "always"}[mode]
        return io.NodeOutput(comfy.model_state.ModelState.open(state_path(filename), create))


class SaveModelState(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SaveModelState",
            display_name="Save Model State",
            category="model/merging",
            description="Writes a model state to models/model_states, adding .safetensors automatically.",
            is_output_node=True,
            inputs=[
                io.ModelState.Input("model_state"),
                io.String.Input("filename", default="ComfyUI"),
                io.Boolean.Input("writethrough", default=True, optional=True, tooltip="Write the file now. When disabled, keep the saved state resident and write it when its model is evicted from RAM."),
            ],
            outputs=[io.ModelState.Output(display_name="model_state", tooltip="The saved state, for chaining or ending a loop.")],
        )

    @classmethod
    def execute(cls, model_state, filename, writethrough=True) -> io.NodeOutput:
        model_state.save(state_path(filename), writethrough=writethrough)
        return io.NodeOutput(model_state)


class ModelStateExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            OpenModelState,
            SaveModelState,
        ]


async def comfy_entrypoint() -> ModelStateExtension:
    return ModelStateExtension()
