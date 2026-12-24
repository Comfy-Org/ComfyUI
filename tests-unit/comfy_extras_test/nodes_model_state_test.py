import asyncio
import math
import threading

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import folder_paths
import comfy.model_state
from comfy.model_state import ModelState
from comfy_extras.nodes_model_state import OpenModelState, SaveModelState, state_path


@pytest.fixture(autouse=True)
def models_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(folder_paths, "models_dir", str(tmp_path / "models"))


def test_model_state_schemas():
    load = OpenModelState.GET_SCHEMA()
    assert load.node_id == "OpenModelState"
    assert load.display_name == "Load or Create Model State"
    assert [i.id for i in load.inputs] == ["filename", "mode"]
    assert load.inputs[0].default == "ComfyUI"
    assert load.inputs[1].options == ["load state", "create state"]
    assert load.inputs[1].default == "load state"
    assert load.outputs[0].display_name == "model_state"
    save = SaveModelState.GET_SCHEMA()
    assert [i.id for i in save.inputs] == ["model_state", "filename"]
    assert save.inputs[1].default == "ComfyUI"
    assert save.outputs[0].display_name == "model_state"


@pytest.mark.parametrize("filename", ["ComfyUI", "ComfyUI.safetensors", "chats/ComfyUI"])
def test_state_path_adds_folder_and_extension(filename, tmp_path):
    path = state_path(filename)
    suffix = filename if filename.endswith(".safetensors") else filename + ".safetensors"
    assert path == str(tmp_path / "models/model_states" / suffix)


@pytest.mark.parametrize("filename", ["../escape", "../../escape", "/escape"])
def test_state_path_rejects_escape(filename):
    with pytest.raises(ValueError, match="inside models/model_states"):
        state_path(filename)


def test_state_path_rejects_symlink_escape(tmp_path):
    directory = tmp_path / "models/model_states"
    directory.mkdir(parents=True)
    (directory / "outside").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="inside models/model_states"):
        state_path("outside/escape")


def test_load_create_and_async_save(tmp_path):
    state, = OpenModelState.execute("chat", "load state").args
    assert state.tensors == {} and state.metadata == {}
    before = OpenModelState.fingerprint_inputs("chat", "load state")
    state.metadata["turn"] = 1
    state.tensors["cache"] = torch.arange(4)
    saved = asyncio.run(SaveModelState.execute(state, "chat"))
    assert saved.args == (state,)
    assert (tmp_path / "models/model_states/chat.safetensors").is_file()
    assert OpenModelState.fingerprint_inputs("chat", "load state") != before
    loaded, = OpenModelState.execute("chat", "load state").args
    assert loaded.metadata == {"turn": 1}
    assert torch.equal(loaded.tensors["cache"], state.tensors["cache"])
    empty, = OpenModelState.execute("chat", "create state").args
    assert not empty.metadata and not empty.tensors
    assert math.isnan(OpenModelState.fingerprint_inputs("chat", "create state"))
    asyncio.run(SaveModelState.execute(empty, "chat"))
    assert not OpenModelState.execute("chat", "load state").args[0].metadata


def test_save_runs_off_event_loop_and_waits_for_write(monkeypatch):
    started = threading.Event()
    finish = threading.Event()
    loop_thread = threading.get_ident()
    state = ModelState()

    def save(tensors, path, metadata):
        assert threading.get_ident() != loop_thread
        started.set()
        assert finish.wait(5)

    read = state._values.read

    def read_on_execution_thread(patcher):
        assert threading.get_ident() == loop_thread
        return read(patcher)

    monkeypatch.setattr(state._values, "read", read_on_execution_thread)
    monkeypatch.setattr(comfy.model_state, "_save_tensors", save)

    async def run():
        task = asyncio.create_task(SaveModelState.execute(state, "chat"))
        try:
            async with asyncio.timeout(5):
                while not started.is_set():
                    await asyncio.sleep(0.001)
            assert not task.done()
        finally:
            finish.set()
        assert (await task).args == (state,)

    asyncio.run(run())


def test_async_save_reports_write_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    state = ModelState()
    monkeypatch.setattr(comfy.model_state, "_save_tensors", fail)
    with pytest.raises(OSError, match="disk full"):
        asyncio.run(SaveModelState.execute(state, "chat"))
