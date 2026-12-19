import contextlib
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_prefetch as prefetch
from comfy.text_encoders.llama import get_graph_owner


def test_dummy_owners_share_one_allocation_recorder(monkeypatch):
    created, released = [], []

    class AllocationGraph:
        rogue_count = 0

        def __init__(self):
            self.pushes = 0
            created.append(self)

        def push(self):
            self.pushes += 1

        def pop(self):
            return False

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy_aimdo.malloc_graph, "record", lambda *args: AllocationGraph())
    module = torch.nn.Module()
    owners = {key: {} for key in (8, 16)}
    for key in (8, 16, 8, 16):
        with prefetch.malloc_graph_scope(torch.device("cuda")):
            graph = prefetch.MALLOC_GRAPHS[threading.get_ident()]
            owner = get_graph_owner(module, owners[key])
            if not hasattr(owner, "_comfy_graph"):
                owner._comfy_graph = {
                    "graph": SimpleNamespace(reset=lambda key=key: released.append(key))}
                graph._comfy_cuda_graph_modules.add(owner)
    assert len(created) == 1
    assert created[0].pushes == 3
    prefetch.cleanup_malloc_graph()
    assert sorted(released) == [8, 16]
    assert all(not hasattr(owners[key][module], "_comfy_graph") for key in owners)
    assert prefetch.MALLOC_GRAPHS == {}


def test_dummy_owner_tracks_real_allocation_without_registering_weights():
    module = torch.nn.Linear(2, 2)
    owners = {}
    owner = get_graph_owner(module, owners)
    assert owner._v_block is None
    module._v_block = object()
    assert get_graph_owner(module, owners) is owner
    assert owner._v_block is module._v_block
    module._v_block = object()
    assert get_graph_owner(module, owners)._v_block is module._v_block
    assert list(owner.parameters()) == []
    assert list(owner.children()) == []
    assert get_graph_owner(module, None) is module
    assert get_graph_owner(module, {}) is not owner


@pytest.mark.parametrize("active", [False, True])
def test_dummy_owners_warm_replay_invalidate_and_cleanup_independently(monkeypatch, active):
    device = torch.device("cuda")
    module = torch.nn.Module()
    module._v_block = "weights"
    owners = {key: get_graph_owner(module, {}) for key in (8, 16)}
    captured, executed, released = [], [], []
    residency = ["original"]
    stream = SimpleNamespace(wait_stream=lambda other: None)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0, abort=lambda: None,
        iterate=lambda scope: False, pause=lambda **kwargs: None, resume=lambda **kwargs: None,
        use_stream=lambda stream: contextlib.nullcontext())

    def capture():
        graph = SimpleNamespace(replays=0, resets=0)

        def replay():
            graph.replays += 1

        def reset():
            graph.resets += 1

        graph.replay, graph.reset = replay, reset
        captured.append(graph)
        return graph

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "GRAPH_WARMED_MODULES", weakref.WeakSet())
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: stream)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *args: (None, True))
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "CUDAGraph", capture)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda block: residency[0])
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", released.append)

    def run(key):
        queue = [None, module, None]
        prefetch.prefetch_queue_pop(queue, device, owners[key], core=lambda: executed.append(key),
                                   enable_graph=True, malloc_scope="block")
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
        assert not hasattr(owners[key], "_v_block_faulted")

    for key in (8, 16):
        run(key)
        assert len(captured) == 0
    assert set(prefetch.GRAPH_WARMED_MODULES) == set(owners.values())
    for key in (8, 16, 8, 16):
        run(key)
    assert executed == [8, 16, 8, 16]
    assert [graph.replays for graph in captured] == [2, 2]

    residency[0] = "changed"
    run(16)
    assert [graph.resets for graph in captured] == [0, 1, 0]
    assert owners[8]._comfy_graph["graph"] is captured[0]
    assert owners[16]._comfy_graph["graph"] is captured[2]
    run(8)
    assert [graph.resets for graph in captured] == [1, 1, 0, 0]
    assert released == ["weights"] * 6
    allocation._comfy_active = active
    prefetch.cleanup_prefetch_queues()
    assert [graph.resets for graph in captured] == [1, 1, 1, 1]
    assert all(not hasattr(owner, "_comfy_graph") for owner in owners.values())
    assert not prefetch.GRAPH_WARMED_MODULES
    assert not prefetch.MALLOC_GRAPHS
