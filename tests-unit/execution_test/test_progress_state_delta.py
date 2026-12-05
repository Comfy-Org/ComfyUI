"""progress_state must not resend every finished node to clients that take deltas.

The full map keeps every finished node, and it was resent on every start,
update, finish and pending event. Over a run of N nodes (or N loop
iterations, which expand into more nodes) that is O(N^2) websocket traffic.
Clients that announce ``supports_progress_state_delta`` now get only the node
that changed. Other clients still get the full map.
"""

from comfy_execution.progress import ProgressRegistry, WebUIProgressHandler


class _DynPrompt:
    def get_display_node_id(self, node_id):
        return node_id

    def get_parent_node_id(self, node_id):
        return None

    def get_real_node_id(self, node_id):
        return node_id


class _Server:
    def __init__(self, client_flags):
        self.client_id = "client"
        self.sockets_metadata = {"client": {"feature_flags": client_flags}}
        self.sent = []

    def send_sync(self, event, data, sid=None):
        self.sent.append((event, data))


def _run_chain(client_flags, n=20):
    registry = ProgressRegistry("prompt-1", _DynPrompt())
    server = _Server(client_flags)
    handler = WebUIProgressHandler(server)
    handler.set_registry(registry)
    registry.register_handler(handler)
    for i in range(n):
        node_id = str(i)
        registry.start_progress(node_id)
        registry.update_progress(node_id, 1, 2)
        registry.finish_progress(node_id)
    return [data for event, data in server.sent if event == "progress_state"]


def test_delta_client_gets_only_the_changed_node():
    messages = _run_chain({"supports_progress_state_delta": True}, n=20)
    assert len(messages) == 60
    assert "delta" not in messages[0]  # the first event of a run is a full snapshot
    assert all(m.get("delta") is True for m in messages[1:])
    assert all(len(m["nodes"]) == 1 for m in messages)
    last = messages[-1]["nodes"]["19"]
    assert last["state"] == "finished"
    assert last["value"] == last["max"] == 2
    # Linear, not quadratic, in the number of nodes.
    assert sum(len(m["nodes"]) for m in messages) == 60


def test_delta_client_sees_pending_transition():
    registry = ProgressRegistry("prompt-1", _DynPrompt())
    server = _Server({"supports_progress_state_delta": True})
    handler = WebUIProgressHandler(server)
    handler.set_registry(registry)
    registry.register_handler(handler)
    registry.start_progress("5")
    registry.pending_progress("5")
    event, data = server.sent[-1]
    assert data["delta"] is True
    assert data["nodes"]["5"]["state"] == "pending"


def test_legacy_client_still_gets_full_map():
    messages = _run_chain({}, n=20)
    assert len(messages) == 60
    assert all("delta" not in m for m in messages)
    assert sorted(messages[-1]["nodes"], key=int) == [str(i) for i in range(20)]
    assert all(v["state"] == "finished" for v in messages[-1]["nodes"].values())


def test_reconnected_delta_client_gets_a_full_snapshot_first():
    registry = ProgressRegistry("prompt-1", _DynPrompt())
    server = _Server({"supports_progress_state_delta": True})
    handler = WebUIProgressHandler(server)
    handler.set_registry(registry)
    registry.register_handler(handler)
    registry.start_progress("a")
    registry.update_progress("a", 1, 2)
    # The client drops while "a" finishes, then reconnects (a new sockets_metadata entry) and negotiates again.
    server.sockets_metadata.pop("client")
    registry.finish_progress("a")
    server.sockets_metadata["client"] = {"feature_flags": {"supports_progress_state_delta": True}}
    registry.start_progress("b")
    registry.update_progress("b", 1, 2)
    messages = [data for event, data in server.sent if event == "progress_state"]
    resync, after = messages[-2], messages[-1]
    assert "delta" not in resync
    assert resync["nodes"]["a"]["state"] == "finished"
    assert resync["nodes"]["b"]["state"] == "running"
    assert after["delta"] is True and list(after["nodes"]) == ["b"]
