"""Tests for the workflow_metadata key/values added to outgoing websocket messages"""

import json

import pytest

import protocol
import server
from comfy_api.feature_flags import SERVER_FEATURE_FLAGS  # noqa: F401


class FakeLoop:
    def call_soon_threadsafe(self, callback, *args):
        callback(*args)


@pytest.fixture
def prompt_server():
    instance = server.PromptServer.__new__(server.PromptServer)
    instance.loop = FakeLoop()
    instance.workflow_metadata = {}
    instance.messages = type("Queue", (), {"sent": [], "put_nowait": lambda self, msg: self.sent.append(msg)})()
    return instance


def sent_data(prompt_server):
    return [data for _, data, _ in prompt_server.messages.sent]


def test_metadata_is_added_to_messages(prompt_server):
    prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
    prompt_server.send_sync("executing", {"node": "1", "prompt_id": "p1"})
    assert sent_data(prompt_server) == [{"workflow_id": "abc", "node": "1", "prompt_id": "p1"}]


def test_messages_carry_the_metadata_of_their_own_prompt(prompt_server):
    # Several prompts can be in flight; each message is labelled by its prompt_id, not by the latest.
    prompt_server.workflow_metadata = {"p1": {"workflow_id": "first"}, "p2": {"workflow_id": "second"}}
    prompt_server.send_sync("executing", {"node": "1", "prompt_id": "p2"})
    prompt_server.send_sync("executing", {"node": "1", "prompt_id": "p1"})
    prompt_server.send_sync("executing", {"node": "1", "prompt_id": "p3"})
    assert [d.get("workflow_id") for d in sent_data(prompt_server)] == ["second", "first", None]


def test_no_metadata_leaves_messages_unchanged(prompt_server):
    prompt_server.send_sync("executing", {"node": "1"})
    assert sent_data(prompt_server) == [{"node": "1"}]
    assert "workflow_id" not in sent_data(prompt_server)[0]


def test_message_fields_win_over_metadata(prompt_server):
    prompt_server.workflow_metadata = {"p1": {"node": "spoofed", "workflow_id": "abc"}}
    prompt_server.send_sync("executed", {"node": "1", "prompt_id": "p1"})
    assert sent_data(prompt_server)[0]["node"] == "1"


def test_status_messages_are_not_touched(prompt_server):
    prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
    prompt_server.send_sync("status", {"status": {"exec_info": {}}})
    assert sent_data(prompt_server) == [{"status": {"exec_info": {}}}]


def test_binary_messages_are_not_touched(prompt_server):
    prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
    prompt_server.send_sync(server.BinaryEventTypes.TEXT, "some text")
    assert sent_data(prompt_server) == ["some text"]


def test_events_without_a_prompt_id_are_not_touched(prompt_server):
    prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
    prompt_server.send_sync("assets.seed.paused", {"reason": "prompt_running"})
    prompt_server.send_sync("logs", {"entries": [], "size": 0})
    assert sent_data(prompt_server) == [
        {"reason": "prompt_running"},
        {"entries": [], "size": 0},
    ]


def test_metadata_is_captured_when_the_message_is_queued(prompt_server):
    prompt_server.workflow_metadata = {"p1": {"workflow_id": "first"}}
    prompt_server.send_sync("execution_success", {"prompt_id": "p1"})
    prompt_server.workflow_metadata = {"p2": {"workflow_id": "second"}}
    assert sent_data(prompt_server)[0]["workflow_id"] == "first"


class TestValidWorkflowMetadata:
    """The dict is merged into outgoing messages, so it is validated at the
    request boundary. A client can also put a value straight into extra_data,
    which the route strips before applying the validated one."""

    def test_dict_within_the_limit_is_accepted(self):
        metadata = {"workflow_id": "abc"}
        assert server.valid_workflow_metadata(
            {"workflow_metadata": metadata}
        ) == metadata

    def test_absent_field(self):
        assert server.valid_workflow_metadata({}) is None

    @pytest.mark.parametrize("value", ["abc", 7, ["abc"], None, True])
    def test_non_dict_is_rejected(self, value):
        assert server.valid_workflow_metadata({"workflow_metadata": value}) is None

    def test_oversized_dict_is_rejected(self):
        assert (
            server.valid_workflow_metadata({"workflow_metadata": {"k": "v" * 300}})
            is None
        )

    def test_dict_at_the_limit_is_accepted(self):
        metadata = {"k": "v" * (256 - len('{"k": ""}'))}
        assert len(json.dumps(metadata)) == 256
        assert server.valid_workflow_metadata({"workflow_metadata": metadata}) == metadata

    def test_empty_dict_is_accepted_and_stamps_nothing(self, prompt_server):
        assert server.valid_workflow_metadata({"workflow_metadata": {}}) == {}
        prompt_server.workflow_metadata = {}
        prompt_server.send_sync("executing", {"prompt_id": "p1"})
        assert sent_data(prompt_server) == [{"prompt_id": "p1"}]


class TestWorkflowMetadataFromPrompt:
    """Cloud stamps workflow_id for any client because it reads the id from the
    job record. Core reads the same id out of the submitted workflow, so a
    client that knows nothing about workflow_metadata gets the same contract."""

    @staticmethod
    def pnginfo(workflow):
        return {"extra_pnginfo": {"workflow": workflow}}

    def test_id_in_the_workflow_is_used(self):
        assert server.workflow_metadata_from_prompt(
            self.pnginfo({"id": "abc", "nodes": []})
        ) == {"workflow_id": "abc"}

    def test_absent_when_the_workflow_has_no_id(self):
        assert server.workflow_metadata_from_prompt(self.pnginfo({"nodes": []})) is None

    def test_absent_when_there_is_no_workflow(self):
        assert server.workflow_metadata_from_prompt({}) is None
        assert server.workflow_metadata_from_prompt({"extra_pnginfo": {}}) is None

    @pytest.mark.parametrize("value", ["abc", 7, [], None])
    def test_non_dict_extra_pnginfo_is_ignored(self, value):
        assert server.workflow_metadata_from_prompt({"extra_pnginfo": value}) is None

    @pytest.mark.parametrize("value", ["abc", 7, [], None])
    def test_non_dict_workflow_is_ignored(self, value):
        assert server.workflow_metadata_from_prompt(self.pnginfo(value)) is None

    def test_oversized_id_is_ignored(self):
        # The id comes from the submitted workflow, so it is as client-controlled
        # as the explicit field and has to meet the same size limit.
        huge = "x" * 300
        assert (
            server.workflow_metadata_from_prompt(self.pnginfo({"id": huge, "nodes": []}))
            is None
        )

    @pytest.mark.parametrize("value", ["", 7, None, {}])
    def test_non_string_or_empty_id_is_ignored(self, value):
        assert (
            server.workflow_metadata_from_prompt(self.pnginfo({"id": value})) is None
        )

    def test_explicit_metadata_wins_over_the_workflow_id(self):
        # The route prefers the validated field and only falls back, so a client
        # that sends both gets the one it asked for.
        json_data = {"workflow_metadata": {"workflow_id": "explicit"}}
        extra_data = self.pnginfo({"id": "from-workflow"})
        metadata = server.valid_workflow_metadata(json_data)
        if metadata is None:
            metadata = server.workflow_metadata_from_prompt(extra_data)
        assert metadata == {"workflow_id": "explicit"}

class TestBinaryPreviewMetadata:
    """The json messages of a prompt carry the client's metadata; the binary
    preview frames of the same prompt should too, so a client can tell which of
    its open workflows a mid-execution preview belongs to.

    Merged in send_sync rather than at publication: messages sit in a queue, so
    by the time publish_loop sends a preview the next prompt may already have
    replaced workflow_metadata, and the frame would carry the wrong workflow."""

    PREVIEW = protocol.BinaryEventTypes.PREVIEW_IMAGE_WITH_METADATA

    @staticmethod
    def preview_metadata(prompt_server):
        """The metadata dict of the last queued preview frame."""
        event, data, _ = prompt_server.messages.sent[-1]
        assert event == protocol.BinaryEventTypes.PREVIEW_IMAGE_WITH_METADATA
        return data[1]

    def test_preview_of_a_prompt_carries_the_metadata(self, prompt_server):
        prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
        prompt_server.send_sync(self.PREVIEW, ("image", {"prompt_id": "p1", "node_id": "3"}))
        sent = self.preview_metadata(prompt_server)
        assert sent["workflow_id"] == "abc"
        assert sent["prompt_id"] == "p1"
        assert sent["node_id"] == "3"

    def test_metadata_cannot_overwrite_the_frame_own_fields(self, prompt_server):
        prompt_server.workflow_metadata = {"p1": {"prompt_id": "spoofed", "node_id": "spoofed"}}
        prompt_server.send_sync(self.PREVIEW, ("image", {"prompt_id": "p1", "node_id": "3"}))
        sent = self.preview_metadata(prompt_server)
        assert sent["prompt_id"] == "p1"
        assert sent["node_id"] == "3"

    def test_absent_when_no_metadata_was_supplied(self, prompt_server):
        prompt_server.workflow_metadata = {}
        prompt_server.send_sync(self.PREVIEW, ("image", {"prompt_id": "p1"}))
        assert "workflow_id" not in self.preview_metadata(prompt_server)

    def test_left_alone_when_the_frame_names_no_prompt(self, prompt_server):
        prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
        prompt_server.send_sync(self.PREVIEW, ("image", {"node_id": "3"}))
        assert "workflow_id" not in self.preview_metadata(prompt_server)

    def test_the_image_half_of_the_tuple_is_untouched(self, prompt_server):
        prompt_server.workflow_metadata = {"p1": {"workflow_id": "abc"}}
        prompt_server.send_sync(self.PREVIEW, ("the-image", {"prompt_id": "p1"}))
        _, data, _ = prompt_server.messages.sent[-1]
        assert data[0] == "the-image"

    def test_a_preview_queued_before_the_next_prompt_keeps_its_own_metadata(
        self, prompt_server
    ):
        # The reason the merge is at enqueue time: this frame belongs to p1, and
        # p2 starting before the queue drains must not relabel it.
        prompt_server.workflow_metadata = {"p1": {"workflow_id": "first"}}
        prompt_server.send_sync(self.PREVIEW, ("image", {"prompt_id": "p1"}))
        prompt_server.workflow_metadata = {"p2": {"workflow_id": "second"}}

        event, data, _ = prompt_server.messages.sent[-1]
        assert data[1]["workflow_id"] == "first"
