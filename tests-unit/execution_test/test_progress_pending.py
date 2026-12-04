"""A node that goes back to waiting for lazy inputs must not stay "running".

Regression: a lazy switch node was started, asked for one of its inputs and
returned PENDING, but stayed "running" in progress_state while the branch it
waited on ran. Clients then showed the switch as the active node.
"""

from comfy_execution.progress import NodeState, ProgressRegistry, WebUIProgressHandler


class _DynPrompt:
    def get_display_node_id(self, node_id):
        return node_id

    def get_parent_node_id(self, node_id):
        return None

    def get_real_node_id(self, node_id):
        return node_id


class _Server:
    def __init__(self):
        self.client_id = "client"
        self.sent = []

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data))


def _registry():
    registry = ProgressRegistry("prompt-1", _DynPrompt())
    server = _Server()
    handler = WebUIProgressHandler(server)
    handler.set_registry(registry)
    registry.register_handler(handler)
    return registry, server


def _running_ids(message):
    event, data = message
    assert event == "progress_state"
    return sorted(k for k, v in data["nodes"].items() if v["state"] == "running")


def test_pending_progress_drops_node_from_running_state():
    registry, server = _registry()

    registry.start_progress("5")  # lazy switch starts, then asks for an input
    registry.pending_progress("5")
    assert registry.nodes["5"]["state"] == NodeState.Pending
    assert _running_ids(server.sent[-1]) == []

    registry.start_progress("9")  # the sampler on the selected branch
    registry.update_progress("9", 3, 20)
    assert _running_ids(server.sent[-1]) == ["9"]

    registry.finish_progress("9")
    registry.start_progress("5")  # switch runs again and finishes
    assert _running_ids(server.sent[-1]) == ["5"]
    registry.finish_progress("5")
    assert registry.nodes["5"]["state"] == NodeState.Finished


def test_pending_progress_ignores_nodes_that_are_not_running():
    registry, server = _registry()

    registry.pending_progress("1")  # never started
    assert "1" not in registry.nodes

    registry.start_progress("2")
    registry.finish_progress("2")
    sent_before = len(server.sent)
    registry.pending_progress("2")  # already finished
    assert registry.nodes["2"]["state"] == NodeState.Finished
    assert len(server.sent) == sent_before
