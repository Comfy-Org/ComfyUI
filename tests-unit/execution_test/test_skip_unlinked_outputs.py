import asyncio

import pytest

import nodes
from comfy_execution.caching import CacheKeySetInputSignature
from comfy_api.latest import io
from comfy_execution.graph import DynamicPrompt
from comfy_execution.graph_utils import GraphBuilder
from comfy_extras.nodes_mage import TextEncodeMageFlowEdit
from comfy_extras.nodes_qwen import TextEncodeQwenImage21
from execution import CacheType, PromptExecutor


class Producer:
    SKIP_UNLINKED_OUTPUTS = True

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING",)}}


class PlainProducer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING",)}}


class Consumer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}


class SkippingPair(io.ComfyNode):
    computed = []

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SkippingPair",
            outputs=[io.String.Output(), io.String.Output()],
            hidden=[io.Hidden.dynprompt, io.Hidden.unique_id],
            skip_unlinked_outputs=True,
        )

    @classmethod
    def execute(cls):
        linked = [i for i in range(2) if cls.hidden.dynprompt.is_output_linked(cls.hidden.unique_id, i)]
        cls.computed.extend(linked)
        return io.NodeOutput(*(str(i) if i in linked else None for i in range(2)))


class ExpandToPair:
    RETURN_TYPES = ("STRING", "STRING")
    FUNCTION = "execute"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    def execute(self):
        graph = GraphBuilder()
        pair = graph.node("SkippingPair")
        return {"result": (pair.out(0), pair.out(1)), "expand": graph.finalize()}


class ExpandAfterPair(ExpandToPair):
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"after": ("STRING",)}}

    def execute(self, after):
        graph = GraphBuilder()
        pair = graph.node("SkippingPair")
        graph.node("Sink", a=pair.out(0))
        return {"result": (pair.out(0), pair.out(1)), "expand": graph.finalize()}


class Sink:
    RETURN_TYPES = ()
    FUNCTION = "execute"
    OUTPUT_NODE = True
    received = []

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"a": ("STRING",)}, "optional": {"b": ("STRING",)}}

    def execute(self, a, b=None):
        self.received.append((a, b))
        return ()


class Server:
    client_id = None

    def send_sync(self, *args, **kwargs):
        pass


class NotChanged:
    async def get(self, node_id):
        return False


@pytest.fixture(autouse=True)
def node_classes(monkeypatch):
    for cls in (Producer, PlainProducer, Consumer, SkippingPair, ExpandToPair, ExpandAfterPair, Sink):
        monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, cls.__name__, cls)


def prompt(producer, consumer_inputs):
    return {
        "1": {"class_type": producer, "inputs": {"text": "a"}},
        "2": {"class_type": "Consumer", "inputs": consumer_inputs},
    }


def keys(original):
    dynprompt = DynamicPrompt(original)
    key_set = CacheKeySetInputSignature(dynprompt, list(original), NotChanged())
    asyncio.run(key_set.add_keys(list(original)))
    return key_set


def test_get_linked_outputs():
    dynprompt = DynamicPrompt(prompt("Producer", {"a": ["1", 0], "b": ["1", 2], "c": 5}))
    assert dynprompt.get_linked_outputs("1") == {0, 2}
    assert dynprompt.get_linked_outputs("2") == set()


def test_link_dropped_by_an_override_still_counts():
    dynprompt = DynamicPrompt(prompt("Producer", {"a": ["1", 0], "b": ["1", 1]}))
    dynprompt.override_node("2", {"class_type": "Consumer", "inputs": {"a": ["1", 0]}})
    assert dynprompt.get_linked_outputs("1") == {0, 1}


def test_linking_an_output_changes_the_producer_key():
    one = keys(prompt("Producer", {"a": ["1", 0]}))
    both = keys(prompt("Producer", {"a": ["1", 0], "b": ["1", 1]}))
    assert one.get_data_key("1") != both.get_data_key("1")


def test_producer_key_ignores_which_consumer_holds_the_link():
    one = keys(prompt("Producer", {"a": ["1", 0]}))
    other = keys(prompt("Producer", {"z": ["1", 0]}))
    assert one.get_data_key("1") == other.get_data_key("1")


def test_descendant_key_ignores_producer_links_it_does_not_read():
    original = prompt("Producer", {"a": ["1", 0]})
    linked = dict(original, **{"3": {"class_type": "Consumer", "inputs": {"b": ["1", 1]}}})
    assert keys(original).get_data_key("2") == keys(linked).get_data_key("2")


def test_nodes_without_the_flag_keep_their_key():
    one = keys(prompt("PlainProducer", {"a": ["1", 0]}))
    both = keys(prompt("PlainProducer", {"a": ["1", 0], "b": ["1", 1]}))
    assert one.get_data_key("1") == both.get_data_key("1")


@pytest.mark.parametrize("producer,sink_inputs,computed,received", [
    ("SkippingPair", {"a": ["1", 0]}, [0], ("0", None)),
    ("SkippingPair", {"a": ["1", 0], "b": ["1", 1]}, [0, 1], ("0", "1")),
    ("ExpandToPair", {"a": ["1", 0], "b": ["1", 1]}, [0, 1], ("0", "1")),
])
def test_execution_skips_only_unlinked_outputs(monkeypatch, producer, sink_inputs, computed, received):
    monkeypatch.setattr(SkippingPair, "computed", [])
    monkeypatch.setattr(Sink, "received", [])
    PromptExecutor(Server(), cache_type=False, cache_args={"ram": 0, "ram_inactive": 0}).execute({
        "1": {"class_type": producer, "inputs": {}},
        "2": {"class_type": "Sink", "inputs": sink_inputs},
    }, "skip-unlinked-outputs", execute_outputs=["2"])
    assert SkippingPair.computed == computed
    assert Sink.received == [received]


def test_expansion_does_not_reuse_a_skipped_output(monkeypatch):
    monkeypatch.setattr(Sink, "received", [])
    PromptExecutor(Server(), cache_type=CacheType.LRU, cache_args={"lru": 10, "ram": 0, "ram_inactive": 0}).execute({
        "1": {"class_type": "SkippingPair", "inputs": {}},
        "2": {"class_type": "ExpandAfterPair", "inputs": {"after": ["1", 0]}},
        "3": {"class_type": "Sink", "inputs": {"a": ["2", 0], "b": ["2", 1]}},
    }, "expansion-after-skip", execute_outputs=["3"])
    assert ("0", "1") in Sink.received


class Clip:
    def tokenize(self, text, **kwargs):
        return text

    def encode_from_tokens_scheduled(self, tokens):
        return [[tokens, {}]]


@pytest.mark.parametrize("encoder", [TextEncodeMageFlowEdit, TextEncodeQwenImage21])
def test_direct_call_encodes_the_negative(encoder):
    positive, negative, _ = encoder.execute(Clip(), "a", "b").result
    assert positive == [["a", {}]]
    assert negative == [["b", {}]]
