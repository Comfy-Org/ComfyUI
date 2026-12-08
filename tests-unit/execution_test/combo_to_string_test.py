from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import execution
import nodes
from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker


class Source:
    RETURN_TYPES = ("COMBO", ["8", "10"], "STRING", "COMBO,BOOLEAN", "COMBO,STRING")


class Target(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="Target", inputs=[
            io.String.Input("text"),
            io.Combo.Input("choice", options=[8, 10]),
            io.MultiType.Input("either", types=[io.String, io.Boolean]),
            io.MultiType.Input("string_or_combo", types=[io.String, io.Combo]),
        ], outputs=[], is_output_node=True)

    @classmethod
    def execute(cls, text, choice, either, string_or_combo):
        return io.NodeOutput()


@pytest.mark.parametrize("input_name,output_index,values,expected", [
    pytest.param("text", 0, [8, "10"], ["8", "10"], id="combo-into-string-converted"),
    pytest.param("text", 1, [8], ["8"], id="list-typed-combo-into-string-converted"),
    pytest.param("choice", 0, [8], [8], id="combo-into-combo-unchanged"),
    pytest.param("either", 0, [8], ["8"], id="combo-into-string-union-converted"),
    pytest.param("string_or_combo", 0, [8], [8], id="union-listing-combo-unchanged"),
    pytest.param("text", 2, [8], [8], id="string-output-unchanged"),
    pytest.param("text", 3, [8], ["8"], id="combo-union-output-converted"),
    pytest.param("either", 3, [True, 8], [True, "8"], id="shared-type-value-unchanged"),
    pytest.param("text", 4, [8, "10"], ["8", "10"], id="combo-string-output-converted"),
])
def test_linked_combo_values_reach_string_inputs_as_strings(monkeypatch, input_name, output_index, values, expected):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "Source", Source)
    cache = SimpleNamespace(outputs=[[], [], [], [], []])
    cache.outputs[output_index] = values
    execution_list = SimpleNamespace(get_cache=lambda node_id, unique_id: cache)
    dynprompt = SimpleNamespace(get_node=lambda node_id: {"class_type": "Source"}, get_original_prompt=lambda: {})

    input_data, _, _ = execution.get_input_data({input_name: ["src", output_index]}, Target, "t", execution_list, dynprompt)

    assert input_data[input_name] == expected


def test_execution_blocker_passes_through_string_conversion(monkeypatch):
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "Source", Source)
    blocker = ExecutionBlocker(None)
    cache = SimpleNamespace(outputs=[[blocker]])
    execution_list = SimpleNamespace(get_cache=lambda node_id, unique_id: cache)
    dynprompt = SimpleNamespace(get_node=lambda node_id: {"class_type": "Source"}, get_original_prompt=lambda: {})

    input_data, _, _ = execution.get_input_data({"text": ["src", 0]}, Target, "t", execution_list, dynprompt)

    assert input_data["text"] == [blocker]
