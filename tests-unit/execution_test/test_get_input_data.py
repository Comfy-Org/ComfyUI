import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
from comfy_execution.graph import DynamicPrompt


class WrapperEcho:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"values": ("ARRAY",)}}

    RETURN_TYPES = ()
    FUNCTION = "echo"
    CATEGORY = "testing"
    OUTPUT_NODE = True

    def echo(self, values):
        return {}


def test_get_input_data_unwraps_value_wrapper_for_prompt_nodes():
    prompt = DynamicPrompt({"node": {"class_type": "WrapperEcho", "inputs": {"values": {"__value__": [1, 2, 3]}}}})

    inputs, _, _ = execution.get_input_data(prompt.get_node("node")["inputs"], WrapperEcho, "node", None, prompt)

    assert inputs["values"] == [[1, 2, 3]]


def test_get_input_data_unwraps_value_wrapper_without_dynprompt():
    inputs, _, _ = execution.get_input_data({"values": {"__value__": [1, 2, 3]}}, WrapperEcho, "node")

    assert inputs["values"] == [[1, 2, 3]]


def test_get_input_data_preserves_value_wrapper_for_ephemeral_nodes():
    # Ephemeral (expanded) nodes are added after validation, so validate_inputs()
    # never unwrapped their inputs; execution must receive them as submitted.
    prompt = DynamicPrompt({"node": {"class_type": "WrapperEcho", "inputs": {"values": 1}}})
    prompt.add_ephemeral_node(
        "child",
        {"class_type": "WrapperEcho", "inputs": {"values": {"__value__": 42, "label": "x"}}},
        "node",
        "child",
    )

    inputs, _, _ = execution.get_input_data(prompt.get_node("child")["inputs"], WrapperEcho, "child", None, prompt)

    assert inputs["values"] == [{"__value__": 42, "label": "x"}]


def test_get_input_data_unwraps_value_wrapper_for_overridden_prompt_nodes():
    prompt = DynamicPrompt({"node": {"class_type": "WrapperEcho", "inputs": {"values": 1}}})
    prompt.override_node("node", {"class_type": "WrapperEcho", "inputs": {"values": {"__value__": [7]}}})

    inputs, _, _ = execution.get_input_data(prompt.get_node("node")["inputs"], WrapperEcho, "node", None, prompt)

    assert inputs["values"] == [[7]]
